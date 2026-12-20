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

#[cfg(all(feature = "encode", feature = "decode"))]
use std::borrow::Cow;
#[cfg(all(feature = "encode", feature = "decode"))]
use std::cell::RefCell;
#[cfg(all(feature = "encode", feature = "decode"))]
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::ops::DerefMut;
use std::slice;
#[cfg(all(feature = "encode", feature = "decode"))]
use std::sync::atomic::AtomicUsize;
#[cfg(all(feature = "encode", feature = "decode"))]
use std::sync::atomic::Ordering;

use super::*;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::filtering::decode::unfilter_tiles_parallel_with_tier;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::filtering::encode::filter_and_compress_full_streaming_with_tier;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::filtering::encode::filter_and_compress_incremental_streaming_with_tier;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::BufferFormat;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::BufferMetadata;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::CompressedTile;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::CompressedTiles;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::format::CompressionMode;
use crate::format::TileRect;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::prelude::*;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::sharding_compression::ShardingCompressor;
#[cfg(all(feature = "encode", feature = "decode"))]
use crate::sharding_compression::ShardingDecompressor;

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
mod decode;
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
mod encode;
#[cfg(all(target_os = "linux", not(miri)))]
pub(in crate::filtering) mod guard_page;
mod negative_contracts;
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
mod phase_a;
#[cfg(not(miri))]
mod proptest_simd;
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
mod scroll;
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
mod tile_cache;

#[cfg(all(feature = "encode", feature = "decode"))]
thread_local! {
    static TEST_CODEC: RefCell<Option<(ShardingCompressor, ShardingDecompressor)>> =
        const { RefCell::new(None) };
}

#[cfg(all(feature = "encode", feature = "decode"))]
pub(super) fn with_test_codec(f: impl FnOnce(&mut ShardingCompressor, &mut ShardingDecompressor)) {
    TEST_CODEC.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let (compressor, decompressor) = borrow.get_or_insert_with(|| {
            (
                ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap(),
                ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap(),
            )
        });
        f(compressor, decompressor);
    });
}

pub(super) fn test_vec(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| (i.wrapping_mul(37).wrapping_add(i / 17) & 0xFF) as u8)
        .collect()
}

#[repr(C, align(64))]
#[derive(Copy, Clone, bytemuck::Zeroable, bytemuck::Pod)]
struct Align64([u8; 64]);

/// 64-byte-aligned byte buffer for SIMD non-temporal streaming tests.
pub(super) struct AlignedBuf64 {
    blocks: Vec<Align64>,
    len: usize,
}

impl AlignedBuf64 {
    pub(super) fn with_len_filled(len: usize, fill: u8) -> Self {
        let blocks = vec![Align64([fill; 64]); len.div_ceil(64)];
        Self { blocks, len }
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        self
    }
}

impl Deref for AlignedBuf64 {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &bytemuck::cast_slice(&self.blocks)[..self.len]
    }
}

impl DerefMut for AlignedBuf64 {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut bytemuck::cast_slice_mut(&mut self.blocks)[..self.len]
    }
}

pub(super) const SENTINEL_BYTE: u8 = 0xA5;
const GUARD_BYTES: usize = 64;
const SENTINEL_BLOCK: [u8; 64] = [SENTINEL_BYTE; 64];

fn assert_all_sentinel(bytes: &[u8], ctx: &str, side: &str) {
    let mut off = 0usize;
    while off < bytes.len() {
        let n = (bytes.len() - off).min(SENTINEL_BLOCK.len());
        if bytes[off..off + n] != SENTINEL_BLOCK[..n] {
            let (rel, &b) = bytes[off..off + n]
                .iter()
                .enumerate()
                .find(|&(_, &b)| b != SENTINEL_BYTE)
                .expect("mismatched chunk must contain non-sentinel byte");
            panic!(
                "{ctx}: {side} sentinel clobbered at byte {} (got {b:#x}, expected {SENTINEL_BYTE:#x})",
                off + rel
            );
        }
        off += n;
    }
}

#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct Align64Uninit([MaybeUninit<u8>; 64]);

/// 64-byte-aligned output buffer that keeps its active payload slice genuinely
/// [`MaybeUninit::uninit`] before a kernel call while flanking it with
/// 64-byte [`SENTINEL_BYTE`] guard zones on both sides.
pub(super) struct GuardedUninitBuf {
    // Safety invariant: `self.total <= self.blocks.len() * 64`,
    // `self.start + self.len <= self.total`, and after any `prepare_*` call
    // every byte in `[0..self.start)` and `[self.start + self.len..self.total)`
    // is initialized to `SENTINEL_BYTE`.
    blocks: Vec<Align64Uninit>,
    start: usize,
    len: usize,
    total: usize,
}

impl GuardedUninitBuf {
    pub(super) fn new() -> Self {
        Self {
            blocks: Vec::new(),
            start: 0,
            len: 0,
            total: 0,
        }
    }

    fn all_bytes(&self) -> &[MaybeUninit<u8>] {
        const { assert!(std::mem::size_of::<Align64Uninit>() == 64) };
        // SAFETY:
        // Operation: `slice::from_raw_parts` over `self.blocks`.
        // Contract: non-null, aligned for `MaybeUninit<u8>` (align 1), valid
        // for reads of `self.total` bytes in one live allocation, no concurrent
        // mutation during `'_`.
        // Evidence: `Vec::as_ptr` is non-null, `Align64Uninit` is `repr(C, align(64))`
        // over `[MaybeUninit<u8>; 64]` with size 64, `self.total <= self.blocks.len() * 64`
        // by type invariant, `MaybeUninit<u8>` permits any byte state, and `&self`
        // prevents mutation for the returned lifetime.
        unsafe { slice::from_raw_parts(self.blocks.as_ptr().cast::<MaybeUninit<u8>>(), self.total) }
    }

    fn all_bytes_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        const { assert!(std::mem::size_of::<Align64Uninit>() == 64) };
        // SAFETY:
        // Operation: `slice::from_raw_parts_mut` over `self.blocks`.
        // Contract: non-null, aligned for `MaybeUninit<u8>` (align 1), valid
        // for reads and writes of `self.total` bytes in one live allocation,
        // exclusive access for `'_`.
        // Evidence: `Vec::as_mut_ptr` is non-null, `Align64Uninit` is `repr(C, align(64))`
        // over `[MaybeUninit<u8>; 64]` with size 64, `self.total <= self.blocks.len() * 64`
        // by type invariant, and `&mut self` grants exclusive access for `'_`.
        unsafe {
            slice::from_raw_parts_mut(
                self.blocks.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                self.total,
            )
        }
    }

    fn prepare_raw(&mut self, byte_len: usize, misalign: usize) {
        let start = GUARD_BYTES + (misalign & 63);
        let total = (start + byte_len + GUARD_BYTES).next_multiple_of(64);
        let needed_blocks = total / 64;
        if self.blocks.len() < needed_blocks {
            self.blocks
                .resize(needed_blocks, Align64Uninit([MaybeUninit::uninit(); 64]));
        }
        // Maintain safety invariant: `total <= self.blocks.len() * 64` and
        // `start + byte_len <= total`; prefix/suffix initialized immediately below.
        self.start = start;
        self.len = byte_len;
        self.total = total;
        let all = self.all_bytes_mut();
        // SAFETY:
        // Operation: `std::ptr::write_bytes` over `all[..start]` and
        // `all[start + byte_len..total]`.
        // Contract: non-null, valid for writes of `start` / `total - (start + byte_len)`
        // bytes within one allocation, and `MaybeUninit<u8>` permits any byte pattern.
        // Evidence: `start + byte_len <= total == all.len()` and `&mut [MaybeUninit<u8>]`
        // provides exclusive write access.
        unsafe {
            std::ptr::write_bytes(all.as_mut_ptr(), SENTINEL_BYTE, start);
            std::ptr::write_bytes(
                all.as_mut_ptr().add(start + byte_len),
                SENTINEL_BYTE,
                total - (start + byte_len),
            );
        }
        let uninit_block = [MaybeUninit::<u8>::uninit(); 64];
        let mut off = 0usize;
        while off < byte_len {
            let n = (byte_len - off).min(uninit_block.len());
            all[start + off..start + off + n].copy_from_slice(&uninit_block[..n]);
            off += n;
        }
    }

    /// Prepares an uninitialized byte target slice of length `byte_len` whose
    /// start address satisfies `ptr.addr() & 63 == misalign & 63`, flanked
    /// by initialized [`SENTINEL_BYTE`] guards.
    pub(super) fn prepare_bytes(
        &mut self,
        byte_len: usize,
        misalign: usize,
    ) -> &mut [MaybeUninit<u8>] {
        self.prepare_raw(byte_len, misalign);
        let start = self.start;
        let len = self.len;
        let slice = &mut self.all_bytes_mut()[start..start + len];
        assert_eq!(slice.as_ptr().addr() & 63, misalign & 63);
        slice
    }

    /// Prepares an uninitialized pixel target slice of length `tw` whose start
    /// address satisfies `ptr.addr() & 63 == misalign & 63`, flanked by
    /// initialized [`SENTINEL_BYTE`] guards.
    pub(super) fn prepare_pixels(
        &mut self,
        tw: usize,
        misalign: usize,
    ) -> &mut [MaybeUninit<Vec4u8>] {
        const {
            assert!(std::mem::size_of::<MaybeUninit<Vec4u8>>() == 4);
            assert!(std::mem::align_of::<MaybeUninit<Vec4u8>>() == 1);
        }
        let bytes = self.prepare_bytes(tw * 4, misalign);
        // SAFETY:
        // Operation: `slice::from_raw_parts_mut` reinterpreting `tw * 4`
        // `MaybeUninit<u8>` bytes as `tw` `MaybeUninit<Vec4u8>` elements.
        // Contract: non-null, aligned for `MaybeUninit<Vec4u8>` (align 1), valid
        // for reads/writes of `tw * 4` bytes in one allocation, exclusive for `'_`.
        // Evidence: `bytes` is a live `&mut [MaybeUninit<u8>]` of length `tw * 4`,
        // `MaybeUninit<Vec4u8>` has size 4 and align 1 (const-asserted), and
        // `bytes` is exclusively borrowed for `'_`.
        unsafe { slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<Vec4u8>>(), tw) }
    }

    fn assert_guards(&self, ctx: &str) {
        let all = self.all_bytes();
        // SAFETY:
        // Operation: `slice::from_raw_parts` over `all[..self.start]` and
        // `all[self.start + self.len..self.total]`.
        // Contract: non-null, aligned for `u8`, valid for reads of initialized
        // bytes in one live allocation, no concurrent mutation for `'_`.
        // Evidence: By `GuardedUninitBuf`'s safety invariant, both guard zones
        // were initialized to `SENTINEL_BYTE` in `prepare_raw`, never exposed to
        // the kernel, and `&self` prevents mutation for `'_`.
        let (prefix, suffix) = unsafe {
            (
                slice::from_raw_parts(all.as_ptr().cast::<u8>(), self.start),
                slice::from_raw_parts(
                    all.as_ptr().add(self.start + self.len).cast::<u8>(),
                    self.total - (self.start + self.len),
                ),
            )
        };
        assert_all_sentinel(prefix, ctx, "prefix");
        assert_all_sentinel(suffix, ctx, "suffix");
    }

    /// Verifies both prefix and suffix sentinels and returns the initialized
    /// payload bytes.
    ///
    /// # Safety
    /// The caller must have initialized all `self.len` bytes returned by the
    /// most recent [`Self::prepare_bytes`] or [`Self::prepare_pixels`] call.
    pub(super) unsafe fn assume_init_bytes_and_check_guards(&self, ctx: &str) -> &[u8] {
        self.assert_guards(ctx);
        let all = self.all_bytes();
        // SAFETY:
        // Operation: `slice::from_raw_parts` over `all[self.start..self.start + self.len]`.
        // Contract: non-null, aligned for `u8`, valid for reads of `self.len`
        // initialized `u8` values in one allocation, no concurrent mutation for `'_`.
        // Evidence: `all` has length `self.total >= self.start + self.len`, caller's
        // `# Safety` precondition guarantees all `self.len` bytes are initialized,
        // and `&self` prevents mutation for `'_`.
        unsafe { slice::from_raw_parts(all.as_ptr().add(self.start).cast::<u8>(), self.len) }
    }

    /// Verifies both prefix and suffix sentinels and returns the initialized
    /// payload pixels.
    ///
    /// # Safety
    /// The caller must have initialized all `self.len` bytes (`self.len % 4 == 0`)
    /// returned by the most recent [`Self::prepare_pixels`] call.
    pub(super) unsafe fn assume_init_pixels_and_check_guards(&self, ctx: &str) -> &[Vec4u8] {
        assert!(self.len.is_multiple_of(4));
        // SAFETY: Caller's `# Safety` precondition guarantees all `self.len` bytes are initialized.
        let bytes = unsafe { self.assume_init_bytes_and_check_guards(ctx) };
        bytemuck::cast_slice(bytes)
    }
}

/// Sentinel-flanked initialized byte buffer for `&mut [u8]` and `&mut [Vec4u8]`
/// kernel destinations, verifying exact alignment and zero prefix/suffix overwrites.
pub(super) struct GuardedBytes {
    buf: Vec<u8>,
    start: usize,
    len: usize,
}

impl GuardedBytes {
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::new(),
            start: 0,
            len: 0,
        }
    }

    fn prepare_slot(&mut self, len: usize, misalign: usize) -> &mut [u8] {
        let needed = GUARD_BYTES + 64 + 64 + len + GUARD_BYTES;
        if self.buf.len() < needed {
            self.buf.resize(needed, SENTINEL_BYTE);
        }
        let base_align = (64 - (self.buf.as_ptr().addr() & 63)) & 63;
        let start = GUARD_BYTES + base_align + (misalign & 63);
        self.start = start;
        self.len = len;
        self.buf[..start].fill(SENTINEL_BYTE);
        self.buf[start + len..].fill(SENTINEL_BYTE);
        let slice = &mut self.buf[start..start + len];
        assert_eq!(slice.as_ptr().addr() & 63, misalign & 63);
        slice
    }

    pub(super) fn prepare_filled(&mut self, len: usize, misalign: usize, fill: u8) -> &mut [u8] {
        let slice = self.prepare_slot(len, misalign);
        slice.fill(fill);
        slice
    }

    pub(super) fn prepare_from(&mut self, src: &[u8], misalign: usize) -> &mut [u8] {
        let slice = self.prepare_slot(src.len(), misalign);
        slice.copy_from_slice(src);
        slice
    }

    pub(super) fn prepare_pixels_from(&mut self, src: &[Vec4u8], misalign: usize) -> &mut [Vec4u8] {
        let bytes = self.prepare_from(bytemuck::cast_slice(src), misalign);
        bytemuck::cast_slice_mut(bytes)
    }

    pub(super) fn check_guards(&self, ctx: &str) -> &[u8] {
        assert_all_sentinel(&self.buf[..self.start], ctx, "prefix");
        assert_all_sentinel(&self.buf[self.start + self.len..], ctx, "suffix");
        &self.buf[self.start..self.start + self.len]
    }

    pub(super) fn check_guards_pixels(&self, ctx: &str) -> &[Vec4u8] {
        bytemuck::cast_slice(self.check_guards(ctx))
    }
}

#[cfg(all(feature = "encode", feature = "decode"))]
pub(super) fn make_textured_document(
    width: usize,
    doc_h: usize,
    stride: usize,
    format: BufferFormat,
) -> Vec<u8> {
    let mut doc = vec![0xAAu8; doc_h * stride];
    for y in 0..doc_h {
        let line_id = y / 18;
        let row_in_line = y % 18;
        for x in 0..width {
            let off = y * stride + x * 4;
            let bg_luma = if (line_id % 5) == 0 { 244u8 } else { 250u8 };
            let is_glyph = (3..=14).contains(&row_in_line)
                && x >= 24
                && x < width.saturating_sub(24)
                && ((x.wrapping_mul(31) ^ y.wrapping_mul(17) ^ line_id.wrapping_mul(131)) % 7) < 2;
            let (b, g, r) = if is_glyph {
                (
                    ((line_id * 29 + x * 3) & 0x7F) as u8,
                    ((line_id * 17 + y * 5) & 0x7F) as u8,
                    ((line_id * 43 + x * 7) & 0x7F) as u8,
                )
            } else {
                (bg_luma, bg_luma.wrapping_sub(2), bg_luma.wrapping_sub(4))
            };
            let a = if format == BufferFormat::Xrgb8888 {
                // Deliberately non-0xFF X-byte to verify Xrgb8888 ignores byte 3.
                ((x.wrapping_mul(13) ^ y.wrapping_mul(7)) & 0xFF) as u8
            } else {
                180u8.wrapping_add(((line_id * 11 + x / 16) & 0x3F) as u8)
            };
            doc[off] = b;
            doc[off + 1] = g;
            doc[off + 2] = r;
            doc[off + 3] = a;
        }
    }
    doc
}

#[cfg(all(feature = "encode", feature = "decode"))]
pub(super) fn assert_canvas_matches_frame(
    canvas: &[u8],
    expected: &[u8],
    metadata: BufferMetadata,
    pad_sentinel: u8,
) {
    let w = metadata.width as usize;
    let h = metadata.height as usize;
    let stride = metadata.stride as usize;
    let vis = w * 4;
    for y in 0..h {
        let row = y * stride;
        for x in 0..w {
            let off = row + x * 4;
            let exp_a = if metadata.format == BufferFormat::Xrgb8888 {
                0xFF
            } else {
                expected[off + 3]
            };
            assert_eq!(
                &canvas[off..off + 4],
                &[expected[off], expected[off + 1], expected[off + 2], exp_a],
                "Pixel mismatch at ({x}, {y}) format={:?}.",
                metadata.format
            );
        }
        if stride > vis {
            assert!(
                canvas[row + vis..row + stride]
                    .iter()
                    .all(|&b| b == pad_sentinel),
                "Stride padding modified on row {y}."
            );
        }
    }
}

#[cfg(all(feature = "encode", feature = "decode"))]
pub(super) fn assert_decodes_at_both_alignments(
    tiles: &CompressedTiles,
    expected: &[u8],
    decompressor: &mut ShardingDecompressor,
) {
    let mut buf = vec![0xAAu8; expected.len() + 68];
    let aligned_off = (64 - (buf.as_ptr() as usize & 63)) & 63;
    decompress_and_unfilter(
        tiles,
        decompressor,
        &mut buf[aligned_off..aligned_off + expected.len()],
    )
    .unwrap();
    assert_eq!(expected, &buf[aligned_off..aligned_off + expected.len()]);

    // Poison before unaligned decode (`STREAM = false` on x86) so solid
    // tiles cannot pass on stale bytes left behind by the aligned decode.
    buf.fill(0xAA);
    decompress_and_unfilter(
        tiles,
        decompressor,
        &mut buf[aligned_off + 4..aligned_off + 4 + expected.len()],
    )
    .unwrap();
    assert_eq!(
        expected,
        &buf[aligned_off + 4..aligned_off + 4 + expected.len()]
    );
}

#[cfg(all(feature = "encode", feature = "decode"))]
pub(super) fn test_roundtrip_2d(
    data: &[u8],
    width: i32,
    height: i32,
    format: BufferFormat,
    compressor: &mut ShardingCompressor,
    decompressor: &mut ShardingDecompressor,
) -> CompressedTiles {
    let metadata = BufferMetadata {
        width,
        height,
        stride: width * 4,
        format,
    };
    assert_eq!(data.len(), (width * height * 4) as usize);
    let data_ptr = data.as_ptr();
    // SAFETY: `data` outlives `buf_ptr` for the duration of this test helper.
    let buf_ptr = unsafe { BufferPointer::new(&data_ptr, data.len()) };

    let tiles = filter_and_compress(buf_ptr, metadata, CompressionMode::Lossless, compressor);
    let mut expected = data.to_vec();
    if format == BufferFormat::Xrgb8888 {
        for px in expected.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }
    assert_decodes_at_both_alignments(&tiles, &expected, decompressor);
    tiles
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
pub(super) fn fill_smooth_photo(buf: &mut [u8], stride_px: usize, rect: TileRect, alpha: u8) {
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let x = rect.x as usize + rx;
            let y = rect.y as usize + ry;
            let off = (y * stride_px + x) * 4;
            // Smooth low-frequency RGB surface (> 10k unique colors, no 35% dominant color).
            let fx = rx as f64 / rect.w as f64;
            let fy = ry as f64 / rect.h as f64;
            let b = (30.0 + 180.0 * fx + 25.0 * (fy * std::f64::consts::TAU).sin())
                .clamp(0.0, 255.0) as u8;
            let g = (40.0 + 160.0 * fy + 30.0 * (fx * std::f64::consts::TAU).cos())
                .clamp(0.0, 255.0) as u8;
            let r =
                (120.0 + 110.0 * ((fx + fy) * std::f64::consts::PI).sin()).clamp(0.0, 255.0) as u8;
            buf[off] = b;
            buf[off + 1] = g;
            buf[off + 2] = r;
            buf[off + 3] = alpha;
        }
    }
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
pub(super) fn fill_ui_text(buf: &mut [u8], stride_px: usize, rect: TileRect, cleartype: bool) {
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let x = rect.x as usize + rx;
            let y = rect.y as usize + ry;
            let off = (y * stride_px + x) * 4;
            // Solid white background on >= 60% of pixels + crisp dark glyph strokes.
            if ry % 8 < 5 || rx % 6 < 3 {
                buf[off..off + 4].copy_from_slice(&[250, 250, 250, 0xFF]);
            } else if cleartype {
                // > 256 unique subpixel-antialiased fringe RGB colors on solid background.
                buf[off] = ((rx * 5 + ry * 3) & 0x7F) as u8;
                buf[off + 1] = ((rx * 7 + ry * 11) & 0x7F) as u8;
                buf[off + 2] = ((rx * 13 + ry * 17) & 0x7F) as u8;
                buf[off + 3] = 0xFF;
            } else {
                buf[off..off + 4].copy_from_slice(&[20, 24, 30, 0xFF]);
            }
        }
    }
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
pub(super) fn rect_psnr_rgb(orig: &[u8], dec: &[u8], stride_px: usize, rect: TileRect) -> f64 {
    let mut sse = 0u64;
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let off = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
            for c in 0..3 {
                let d = i32::from(orig[off + c]) - i32::from(dec[off + c]);
                sse += (d * d) as u64;
            }
        }
    }
    if sse == 0 {
        return f64::INFINITY;
    }
    let n_ch = (rect.w as u64) * (rect.h as u64) * 3;
    10.0 * (255.0 * 255.0 / (sse as f64 / n_ch as f64)).log10()
}

/// Compares `kernel` bit-for-bit against [`ScalarKernel`] across all edge
/// widths (`1..=65`, `127..=129`, `255`, `256`, `300`) for every row primitive.
pub(super) fn verify_kernel_matches_scalar<K: RowKernel>(kernel: K, tier_name: &str) {
    // Exhaustive `tw = 0..=256, 300` parity for `merge_bgrx_alpha_row`
    // (varying & constant alpha, aligned STREAM=true & unaligned STREAM=false)
    // and `merge_bgrx_alpha_row_in_place` against `ScalarKernel`.
    let merge_widths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 16, 17, 64, 65]
    } else {
        (0..=256).chain([300]).collect()
    };
    let mut merge_dst_buf = GuardedUninitBuf::new();
    let mut merge_ip_buf = GuardedBytes::new();
    for tw in merge_widths {
        let bgrx_src: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 19 + tw * 7) as u32;
                Vec4u8(
                    ((k * k + 13) & 0xFF) as u8,
                    ((k * 31 + 5) & 0xFF) as u8,
                    ((k * 17 + 201) & 0xFF) as u8,
                    ((i * 13 + 7) & 0xFF) as u8,
                )
            })
            .collect();
        let merge_alpha: Vec<u8> = (0..tw).map(|i| ((i * 37 + tw * 5) & 0xFF) as u8).collect();
        let mut ref_var_buf = GuardedUninitBuf::new();
        let mut ref_const_buf = GuardedUninitBuf::new();
        // SAFETY: `bgrx_src`, `merge_alpha`, and the prepared destination slices
        // have matching length `tw`; `STREAM = false` requires no extra alignment.
        unsafe {
            ScalarKernel.merge_bgrx_alpha_row::<false, false>(
                &bgrx_src,
                &merge_alpha,
                0,
                ref_var_buf.prepare_pixels(tw, 0),
            );
            ScalarKernel.merge_bgrx_alpha_row::<false, true>(
                &bgrx_src,
                &[],
                0x7E,
                ref_const_buf.prepare_pixels(tw, 0),
            );
        }
        // SAFETY: `ScalarKernel::merge_bgrx_alpha_row` initialized all `tw` pixels above.
        let ref_var =
            unsafe { ref_var_buf.assume_init_pixels_and_check_guards("scalar merge var") };
        // SAFETY: `ScalarKernel::merge_bgrx_alpha_row` initialized all `tw` pixels above.
        let ref_const =
            unsafe { ref_const_buf.assume_init_pixels_and_check_guards("scalar merge const") };
        for (stream, misalign) in [(true, 0usize), (false, 4usize)] {
            let dst_uninit = merge_dst_buf.prepare_pixels(tw, misalign);
            // SAFETY: `bgrx_src`, `merge_alpha`, and `dst_uninit` have length `tw`;
            // when `stream` is `true`, `misalign == 0` guarantees 64-byte alignment
            // (`>= K::STREAM_ALIGN`).
            unsafe {
                if stream && K::STREAM_ALIGN > 1 {
                    kernel.merge_bgrx_alpha_row::<true, false>(
                        &bgrx_src,
                        &merge_alpha,
                        0,
                        dst_uninit,
                    );
                } else {
                    kernel.merge_bgrx_alpha_row::<false, false>(
                        &bgrx_src,
                        &merge_alpha,
                        0,
                        dst_uninit,
                    );
                }
            }
            kernel.fence_stream();
            let ctx = format!("[{tier_name}] merge_bgrx_alpha_row varying tw={tw} stream={stream}");
            // SAFETY: `merge_bgrx_alpha_row` initialized all `tw` destination pixels above.
            let got = unsafe { merge_dst_buf.assume_init_pixels_and_check_guards(&ctx) };
            assert_eq!(got, ref_var, "{ctx}");

            let dst_uninit = merge_dst_buf.prepare_pixels(tw, misalign);
            // SAFETY: `bgrx_src` and `dst_uninit` have length `tw`; when `stream` is
            // `true`, `misalign == 0` guarantees 64-byte alignment (`>= K::STREAM_ALIGN`).
            unsafe {
                if stream && K::STREAM_ALIGN > 1 {
                    kernel.merge_bgrx_alpha_row::<true, true>(&bgrx_src, &[], 0x7E, dst_uninit);
                } else {
                    kernel.merge_bgrx_alpha_row::<false, true>(&bgrx_src, &[], 0x7E, dst_uninit);
                }
            }
            kernel.fence_stream();
            let ctx = format!("[{tier_name}] merge_bgrx_alpha_row const tw={tw} stream={stream}");
            // SAFETY: `merge_bgrx_alpha_row` initialized all `tw` destination pixels above.
            let got = unsafe { merge_dst_buf.assume_init_pixels_and_check_guards(&ctx) };
            assert_eq!(got, ref_const, "{ctx}");

            let dst_ip = merge_ip_buf.prepare_pixels_from(&bgrx_src, misalign);
            kernel.merge_bgrx_alpha_row_in_place::<false>(dst_ip, &merge_alpha, 0);
            let ctx = format!("[{tier_name}] merge_bgrx_alpha_row_in_place varying tw={tw}");
            assert_eq!(merge_ip_buf.check_guards_pixels(&ctx), ref_var, "{ctx}");

            let dst_ip = merge_ip_buf.prepare_pixels_from(&bgrx_src, misalign);
            kernel.merge_bgrx_alpha_row_in_place::<true>(dst_ip, &[], 0x7E);
            let ctx = format!("[{tier_name}] merge_bgrx_alpha_row_in_place const tw={tw}");
            assert_eq!(merge_ip_buf.check_guards_pixels(&ctx), ref_const, "{ctx}");
        }
    }

    let widths: Vec<usize> = if cfg!(miri) {
        vec![1, 16, 17, 64, 65]
    } else {
        (1..=65)
            .chain([127, 128, 129, 192, 205, 255, 256, 300])
            .collect()
    };
    for tw in widths {
        let row_b = tw * 3;
        let raw0: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 19 + tw * 7) as u32;
                Vec4u8(
                    ((k * k + 13) & 0xFF) as u8,
                    ((k * 31 + 5) & 0xFF) as u8,
                    ((k * 17 + 201) & 0xFF) as u8,
                    ((k * 23 + 3) & 0xFF) as u8,
                )
            })
            .collect();
        let raw1: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 29 + tw * 11 + 3) as u32;
                Vec4u8(
                    ((k * 13 + 7) & 0xFF) as u8,
                    ((k * k * 3 + 128) & 0xFF) as u8,
                    ((k * 41 + 99) & 0xFF) as u8,
                    ((k * 7 + 128) & 0xFF) as u8,
                )
            })
            .collect();

        let p0 = raw0.as_ptr();
        let p1 = raw1.as_ptr();
        // SAFETY: `raw0` and `raw1` outlive `bp0` and `bp1`.
        let bp0 = unsafe { BufferPointer::new(&p0, tw) };
        // SAFETY: `raw1` outlives `bp1`.
        let bp1 = unsafe { BufferPointer::new(&p1, tw) };

        let (mut bgr0_s, mut bgr0_a) = (vec![0u8; row_b], vec![0u8; row_b]);
        let (mut bgr1_s, mut bgr1_a) = (vec![0u8; row_b], vec![0u8; row_b]);
        let (mut alp0_s, mut alp0_a) = (vec![0u8; tw], vec![0u8; tw]);
        let (mut alp1_s, mut alp1_a) = (vec![0u8; tw], vec![0u8; tw]);

        ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_s, &mut alp0_s);
        kernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_a, &mut alp0_a);
        assert_eq!(
            bgr0_a, bgr0_s,
            "[{tier_name}] bgra_to_subgreen_bgr3<true> tw={tw}"
        );
        assert_eq!(alp0_a, alp0_s, "[{tier_name}] alpha extract tw={tw}");

        let mut bgr0_noalpha = vec![0u8; row_b];
        kernel.bgra_to_subgreen_bgr3::<false>(bp0, &mut bgr0_noalpha, &mut []);
        assert_eq!(
            bgr0_noalpha, bgr0_s,
            "[{tier_name}] bgra_to_subgreen_bgr3<false> tw={tw}"
        );

        ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_s, &mut alp1_s);
        kernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_a, &mut alp1_a);
        assert_eq!(bgr1_a, bgr1_s, "[{tier_name}] bgra1 tw={tw}");

        // Fused row-0 (`None`/`Sub`) and 4-predictor capped-SAD costs + forward/inverse.
        let (mut f_s, mut f_a) = (vec![0u8; row_b], vec![0u8; row_b]);
        assert_eq!(
            kernel.row_sub3_forward_and_costs(&bgr0_a, &mut f_a),
            ScalarKernel.row_sub3_forward_and_costs(&bgr0_s, &mut f_s),
            "[{tier_name}] row_sub3_forward_and_costs tw={tw}"
        );
        assert_eq!(f_a, f_s, "[{tier_name}] sub3 fwd_and_costs out tw={tw}");

        let (mut up_s, mut up_a) = (vec![0xBBu8; row_b], vec![0xBBu8; row_b]);
        assert_eq!(
            kernel.row_up_forward_and_costs_all4(&bgr1_a, &bgr0_a, &mut up_a),
            ScalarKernel.row_up_forward_and_costs_all4(&bgr1_s, &bgr0_s, &mut up_s),
            "[{tier_name}] row_up_forward_and_costs_all4 tw={tw}"
        );
        assert_eq!(
            up_a, up_s,
            "[{tier_name}] row_up_forward_and_costs_all4 out tw={tw}"
        );

        // Sub3 forward + inverse
        f_a.fill(0xAA);
        f_s.fill(0xAA);
        kernel.row_sub3_forward(&bgr0_a, &mut f_a);
        ScalarKernel.row_sub3_forward(&bgr0_s, &mut f_s);
        assert_eq!(f_a, f_s, "[{tier_name}] sub3 fwd tw={tw}");
        let mut inv = vec![0xAAu8; row_b];
        kernel.row_sub3_inverse(&f_a, &mut inv);
        assert_eq!(inv, bgr0_s, "[{tier_name}] sub3 inv tw={tw}");

        // Up forward + inverse
        f_a.fill(0xAA);
        f_s.fill(0xAA);
        kernel.row_up_forward(&bgr1_a, &bgr0_a, &mut f_a);
        ScalarKernel.row_up_forward(&bgr1_s, &bgr0_s, &mut f_s);
        assert_eq!(f_a, f_s, "[{tier_name}] up fwd tw={tw}");
        inv.fill(0xAA);
        kernel.row_up_inverse(&f_a, &bgr0_a, &mut inv);
        assert_eq!(inv, bgr1_s, "[{tier_name}] up inv tw={tw}");

        // Sub3 in-place (on `up` -> produces `SubUp3`) + inverse
        let mut su_a = up_a.clone();
        let mut su_s = up_s.clone();
        kernel.row_sub3_forward_in_place(&mut su_a);
        ScalarKernel.row_sub3_forward_in_place(&mut su_s);
        assert_eq!(su_a, su_s, "[{tier_name}] sub3 in-place tw={tw}");
        inv.fill(0xAA);
        kernel.row_subup3_inverse(&su_a, &bgr0_a, &mut inv);
        assert_eq!(inv, bgr1_s, "[{tier_name}] subup3 inv tw={tw}");

        // End-to-end `select_and_filter_row` parity for row 0 and row > 0.
        let (mut sel_s, mut sel_a) = (vec![0xAAu8; row_b], vec![0xAAu8; row_b]);
        let p0_s = select_and_filter_row(ScalarKernel, 0, &bgr0_s, &[], &mut sel_s);
        let p0_a = select_and_filter_row(kernel, 0, &bgr0_a, &[], &mut sel_a);
        assert_eq!(
            p0_a, p0_s,
            "[{tier_name}] select_and_filter row 0 p tw={tw}"
        );
        assert_eq!(
            sel_a, sel_s,
            "[{tier_name}] select_and_filter row 0 out tw={tw}"
        );

        let p1_s = select_and_filter_row(ScalarKernel, 1, &bgr1_s, &bgr0_s, &mut sel_s);
        let p1_a = select_and_filter_row(kernel, 1, &bgr1_a, &bgr0_a, &mut sel_a);
        assert_eq!(
            p1_a, p1_s,
            "[{tier_name}] select_and_filter row 1 p tw={tw}"
        );
        assert_eq!(
            sel_a, sel_s,
            "[{tier_name}] select_and_filter row 1 out tw={tw}"
        );

        // Sub1 & Up on alpha plane
        let (mut af_s, mut af_a) = (vec![0u8; tw], vec![0u8; tw]);
        ScalarKernel.row_sub1_forward(&alp0_s, &mut af_s);
        kernel.row_sub1_forward(&alp0_a, &mut af_a);
        assert_eq!(af_a, af_s, "[{tier_name}] sub1 fwd tw={tw}");
        let mut a_inv = vec![0xAAu8; tw];
        kernel.row_sub1_inverse(&af_a, &mut a_inv);
        assert_eq!(a_inv, alp0_s, "[{tier_name}] sub1 inv tw={tw}");

        ScalarKernel.row_up_forward(&alp1_s, &alp0_s, &mut af_s);
        kernel.row_up_forward(&alp1_a, &alp0_a, &mut af_a);
        assert_eq!(af_a, af_s, "[{tier_name}] alpha up fwd tw={tw}");
        kernel.row_up_inverse(&af_a, &alp0_a, &mut a_inv);
        assert_eq!(a_inv, alp1_s, "[{tier_name}] alpha up inv tw={tw}");

        // Unpack BGR3 -> BGRA (constant alpha and varying alpha, both alignments)
        let mut dst_buf = GuardedUninitBuf::new();
        for (stream, misalign) in [(true, 0usize), (false, 4usize)] {
            let dst_uninit = dst_buf.prepare_pixels(tw, misalign);
            // SAFETY: `bgr0_a` has `tw * 3` bytes, `alp0_a` has `tw` bytes, and
            // `misalign == 0` guarantees 64-byte alignment when `stream` is `true`.
            unsafe {
                if stream && K::STREAM_ALIGN > 1 {
                    kernel.subgreen_bgr3_to_bgra::<true, false>(&bgr0_a, &alp0_a, 0, dst_uninit);
                } else {
                    kernel.subgreen_bgr3_to_bgra::<false, false>(&bgr0_a, &alp0_a, 0, dst_uninit);
                }
            }
            kernel.fence_stream();
            let ctx = format!("[{tier_name}] unpack varying alpha tw={tw} stream={stream}");
            // SAFETY: `subgreen_bgr3_to_bgra` initialized all `tw` pixels above.
            let dst_init = unsafe { dst_buf.assume_init_pixels_and_check_guards(&ctx) };
            assert_eq!(dst_init, &raw0[..], "{ctx}");

            let const_alphas: &[u8] = if cfg!(miri) {
                &[0x00u8, 0xFF]
            } else {
                &[0x00u8, 0x7E, 0xFF]
            };
            for &ca in const_alphas {
                let dst_uninit = dst_buf.prepare_pixels(tw, misalign);
                // SAFETY: `bgr0_a` has `tw * 3` bytes and `misalign == 0` guarantees
                // 64-byte alignment when `stream` is `true`.
                unsafe {
                    if stream && K::STREAM_ALIGN > 1 {
                        kernel.subgreen_bgr3_to_bgra::<true, true>(&bgr0_a, &[], ca, dst_uninit);
                    } else {
                        kernel.subgreen_bgr3_to_bgra::<false, true>(&bgr0_a, &[], ca, dst_uninit);
                    }
                }
                kernel.fence_stream();
                let ctx =
                    format!("[{tier_name}] unpack const alpha {ca:#04x} tw={tw} stream={stream}");
                // SAFETY: `subgreen_bgr3_to_bgra` initialized all `tw` pixels above.
                let dst_init = unsafe { dst_buf.assume_init_pixels_and_check_guards(&ctx) };
                for (got, exp) in dst_init.iter().zip(&raw0) {
                    assert_eq!(*got, Vec4u8(exp.0, exp.1, exp.2, ca), "{ctx}");
                }
            }

            // Splat row
            let px = Vec4u8(0x11, 0x22, 0x33, 0x44);
            let dst_uninit = dst_buf.prepare_pixels(tw, misalign);
            // SAFETY: `misalign == 0` guarantees 64-byte alignment when `stream` is `true`.
            unsafe {
                if stream && K::STREAM_ALIGN > 1 {
                    kernel.splat_row::<true>(dst_uninit, px);
                } else {
                    kernel.splat_row::<false>(dst_uninit, px);
                }
            }
            kernel.fence_stream();
            let ctx = format!("[{tier_name}] splat_row tw={tw} stream={stream}");
            // SAFETY: `splat_row` initialized all `tw` pixels above.
            let dst_init = unsafe { dst_buf.assume_init_pixels_and_check_guards(&ctx) };
            assert!(dst_init.iter().all(|&p| p == px), "{ctx}");

            // Streaming row copy (`tw % 16 == 0` and aligned `dst`)
            if stream && tw.is_multiple_of(16) {
                let dst_uninit = dst_buf.prepare_pixels(tw, misalign);
                // SAFETY: `raw0.len() == tw`, `tw % 16 == 0`, and `misalign == 0`
                // guarantees 64-byte alignment (`>= K::STREAM_ALIGN`).
                unsafe { kernel.copy_row_stream(&raw0, dst_uninit) };
                kernel.fence_stream();
                let ctx = format!("[{tier_name}] copy_row_stream tw={tw}");
                // SAFETY: `copy_row_stream` initialized all `tw` pixels above.
                let dst_init = unsafe { dst_buf.assume_init_pixels_and_check_guards(&ctx) };
                assert_eq!(dst_init, &raw0[..], "{ctx}");
            }
        }
        kernel.fence_stream();

        // `is_constant_plane` on constant + single perturbed byte at start/mid/end.
        let mut plane = vec![0x5Au8; tw];
        assert_eq!(
            kernel.is_constant_plane(&plane),
            Some(0x5A),
            "[{tier_name}] const plane tw={tw}"
        );
        plane[tw - 1] ^= 1;
        assert_eq!(
            kernel.is_constant_plane(&plane),
            if tw == 1 { Some(0x5B) } else { None },
            "[{tier_name}] const plane end perturb tw={tw}"
        );
        if tw > 1 {
            plane[tw - 1] = 0x5A;
            plane[tw / 2] ^= 1;
            assert_eq!(
                kernel.is_constant_plane(&plane),
                None,
                "[{tier_name}] const plane mid perturb tw={tw}"
            );
        }
    }
    // Verify `row_sub3_inverse` on arbitrary (including non-multiple-of-3) byte
    // lengths across `0..=65` and the `192 B` / `48 B` AVX-512 loop boundaries.
    let inv_lens: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 3, 15, 16, 48, 65, 192, 195]
    } else {
        (0..=65usize)
            .chain([
                191, 192, 193, 194, 195, 239, 240, 241, 242, 383, 384, 385, 431, 432, 433,
            ])
            .collect()
    };
    for len in inv_lens {
        let src: Vec<u8> = (0..len)
            .map(|j| ((j * 37 + len * 13 + 7) & 0xFF) as u8)
            .collect();
        let (mut dst_s, mut dst_a) = (vec![0xAAu8; len], vec![0xAAu8; len]);
        ScalarKernel.row_sub3_inverse(&src, &mut dst_s);
        kernel.row_sub3_inverse(&src, &mut dst_a);
        assert_eq!(dst_a, dst_s, "[{tier_name}] row_sub3_inverse len={len}");
    }

    // Adversarial `bgra_to_subgreen_bgr3` boundary cases across `64 px`
    // (`192 B`), `16 px` (`48 B`), and `< 16 px` tails: extreme `0x00`/`0xFF`/
    // `0x80` wraparound and zero-RGB + non-zero-alpha leak probes.
    let adv_widths: &[usize] = if cfg!(miri) {
        &[16, 64]
    } else {
        &[16, 48, 64, 85, 128, 192, 205]
    };
    for &tw in adv_widths {
        let row_b = tw * 3;
        let wrap: Vec<Vec4u8> = (0..tw)
            .map(|i| match i % 4 {
                0 => Vec4u8(0x00, 0xFF, 0x01, 0xFE),
                1 => Vec4u8(0xFF, 0x00, 0x80, 0x7F),
                2 => Vec4u8(0x7F, 0x80, 0x00, 0xFF),
                _ => Vec4u8(0x00, 0x00, 0x00, ((i * 29 + 0xA5) & 0xFF) as u8 | 1),
            })
            .collect();
        let pw = wrap.as_ptr();
        // SAFETY: `wrap` outlives `bpw`.
        let bpw = unsafe { BufferPointer::new(&pw, tw) };
        let (mut bgr_s, mut bgr_a, mut bgr_noa) = (
            vec![0xCCu8; row_b],
            vec![0xCCu8; row_b],
            vec![0xCCu8; row_b],
        );
        let (mut alp_s, mut alp_a) = (vec![0xDDu8; tw], vec![0xDDu8; tw]);
        ScalarKernel.bgra_to_subgreen_bgr3::<true>(bpw, &mut bgr_s, &mut alp_s);
        kernel.bgra_to_subgreen_bgr3::<true>(bpw, &mut bgr_a, &mut alp_a);
        kernel.bgra_to_subgreen_bgr3::<false>(bpw, &mut bgr_noa, &mut []);
        assert_eq!(bgr_a, bgr_s, "[{tier_name}] adv subgreen<true> tw={tw}");
        assert_eq!(alp_a, alp_s, "[{tier_name}] adv alpha<true> tw={tw}");
        assert_eq!(bgr_noa, bgr_s, "[{tier_name}] adv subgreen<false> tw={tw}");
    }

    // Exhaustive width sweep (`0..=256` and `300`, covering every SIMD
    // main-loop, 48B/24B/12B/8px/4px tail, and scalar-tail boundary) for
    // `bgra_to_subgreen_bgr3`, the fused 4-predictor selector/filter,
    // `row_sub3_inverse`, `row_subup3_inverse`, `subgreen_bgr3_to_bgra`, and
    // fused `row_up_subgreen_bgr3_to_bgra` (all `STREAM`/`CONST_ALPHA`/
    // `WRITE_DEC` combinations + aligned/unaligned `dst`).
    let mut sweep_dst_buf = GuardedUninitBuf::new();
    let mut sweep_dec_buf = GuardedBytes::new();
    let sweep_widths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 7, 16, 17, 64, 65]
    } else {
        (0..=256usize).chain([300]).collect()
    };
    for tw in sweep_widths {
        let row_b = tw * 3;
        let raw0: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 37 + tw * 13 + 1) as u32;
                Vec4u8(
                    ((k * 19 + 3) & 0xFF) as u8,
                    ((k * 11 + 128) & 0xFF) as u8,
                    ((k * 23 + 77) & 0xFF) as u8,
                    ((k * 7 + 19) & 0xFF) as u8,
                )
            })
            .collect();
        let raw1: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 41 + tw * 5 + 9) as u32;
                Vec4u8(
                    ((k * 13 + 128) & 0xFF) as u8,
                    ((k * 29 + 7) & 0xFF) as u8,
                    ((k * 17 + 211) & 0xFF) as u8,
                    ((k * 31 + 55) & 0xFF) as u8,
                )
            })
            .collect();
        let p0 = raw0.as_ptr();
        let p1 = raw1.as_ptr();
        // SAFETY: `raw0` outlives `bp0`.
        let bp0 = unsafe { BufferPointer::new(&p0, tw) };
        // SAFETY: `raw1` outlives `bp1`.
        let bp1 = unsafe { BufferPointer::new(&p1, tw) };

        let (mut bgr0_s, mut bgr0_a) = (vec![0xCCu8; row_b], vec![0xCCu8; row_b]);
        let (mut bgr1_s, mut bgr1_a) = (vec![0xCCu8; row_b], vec![0xCCu8; row_b]);
        let (mut alp0_s, mut alp0_a) = (vec![0xCCu8; tw], vec![0xCCu8; tw]);
        let (mut alp1_s, mut alp1_a) = (vec![0xCCu8; tw], vec![0xCCu8; tw]);
        ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_s, &mut alp0_s);
        kernel.bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_a, &mut alp0_a);
        assert_eq!(bgr0_a, bgr0_s, "[{tier_name}] sweep subgreen<true> tw={tw}");
        assert_eq!(alp0_a, alp0_s, "[{tier_name}] sweep alpha tw={tw}");

        let mut bgr0_noa = vec![0xCCu8; row_b];
        kernel.bgra_to_subgreen_bgr3::<false>(bp0, &mut bgr0_noa, &mut []);
        assert_eq!(
            bgr0_noa, bgr0_s,
            "[{tier_name}] sweep subgreen<false> tw={tw}"
        );

        ScalarKernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_s, &mut alp1_s);
        kernel.bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_a, &mut alp1_a);
        assert_eq!(bgr1_a, bgr1_s, "[{tier_name}] sweep subgreen row1 tw={tw}");
        assert_eq!(alp1_a, alp1_s, "[{tier_name}] sweep alpha row1 tw={tw}");

        let (mut up_s, mut up_a) = (vec![0xBBu8; row_b], vec![0xBBu8; row_b]);
        assert_eq!(
            kernel.row_up_forward_and_costs_all4(&bgr1_a, &bgr0_a, &mut up_a),
            ScalarKernel.row_up_forward_and_costs_all4(&bgr1_s, &bgr0_s, &mut up_s),
            "[{tier_name}] sweep row_up_forward_and_costs_all4 tw={tw}"
        );
        assert_eq!(up_a, up_s, "[{tier_name}] sweep up_out tw={tw}");

        // Inverse `Sub3` and `SubUp3` parity across every width `0..=256, 300`.
        let (mut sub_f, mut inv_a) = (vec![0xAAu8; row_b], vec![0x55u8; row_b]);
        ScalarKernel.row_sub3_forward(&bgr0_s, &mut sub_f);
        kernel.row_sub3_inverse(&sub_f, &mut inv_a);
        assert_eq!(
            inv_a, bgr0_s,
            "[{tier_name}] sweep row_sub3_inverse tw={tw}"
        );

        let (mut ip_s, mut ip_a) = (up_s.clone(), up_a.clone());
        kernel.row_sub3_forward_in_place(&mut ip_a);
        ScalarKernel.row_sub3_forward_in_place(&mut ip_s);
        assert_eq!(
            ip_a, ip_s,
            "[{tier_name}] sweep row_sub3_forward_in_place tw={tw}"
        );
        inv_a.fill(0x55);
        kernel.row_subup3_inverse(&ip_a, &bgr0_s, &mut inv_a);
        assert_eq!(
            inv_a, bgr1_s,
            "[{tier_name}] sweep row_subup3_inverse tw={tw}"
        );

        // `subgreen_bgr3_to_bgra` and fused `row_up_subgreen_bgr3_to_bgra`
        // across all `STREAM`/`CONST_ALPHA`/`WRITE_DEC` combinations and both
        // aligned and unaligned destinations.
        for (stream, misalign) in [(true, 0usize), (false, 4usize)] {
            let do_stream = stream && K::STREAM_ALIGN > 1;

            // 1. `subgreen_bgr3_to_bgra` varying alpha & const alpha
            let dst_u = sweep_dst_buf.prepare_pixels(tw, misalign);
            // SAFETY: Input slices match `tw`; `misalign == 0` guarantees
            // 64-byte alignment when `do_stream` is `true`.
            unsafe {
                if do_stream {
                    kernel.subgreen_bgr3_to_bgra::<true, false>(&bgr1_s, &alp1_s, 0, dst_u);
                } else {
                    kernel.subgreen_bgr3_to_bgra::<false, false>(&bgr1_s, &alp1_s, 0, dst_u);
                }
            }
            kernel.fence_stream();
            let ctx =
                format!("[{tier_name}] sweep subgreen_bgr3_to_bgra var tw={tw} stream={stream}");
            // SAFETY: `subgreen_bgr3_to_bgra` initialized all `tw` pixels above.
            let dst = unsafe { sweep_dst_buf.assume_init_pixels_and_check_guards(&ctx) };
            assert_eq!(dst, &raw1[..], "{ctx}");

            // Alternate `const_alpha` between `0x00` (even `tw`, catching any
            // leaked non-zero alpha byte from unmasked 64 B loads) and `0xC3`.
            let ca_unpack = if tw.is_multiple_of(2) { 0x00u8 } else { 0xC3u8 };
            let dst_u = sweep_dst_buf.prepare_pixels(tw, misalign);
            // SAFETY: Input slices match `tw`; `misalign == 0` guarantees
            // 64-byte alignment when `do_stream` is `true`.
            unsafe {
                if do_stream {
                    kernel.subgreen_bgr3_to_bgra::<true, true>(&bgr1_s, &[], ca_unpack, dst_u);
                } else {
                    kernel.subgreen_bgr3_to_bgra::<false, true>(&bgr1_s, &[], ca_unpack, dst_u);
                }
            }
            kernel.fence_stream();
            let ctx =
                format!("[{tier_name}] sweep subgreen_bgr3_to_bgra const tw={tw} stream={stream}");
            // SAFETY: `subgreen_bgr3_to_bgra` initialized all `tw` pixels above.
            let dst = unsafe { sweep_dst_buf.assume_init_pixels_and_check_guards(&ctx) };
            for (got, exp) in dst.iter().zip(&raw1) {
                assert_eq!(*got, Vec4u8(exp.0, exp.1, exp.2, ca_unpack), "{ctx}");
            }

            // 2. Fused `row_up_subgreen_bgr3_to_bgra` (`WRITE_DEC = true/false`,
            //    `CONST_ALPHA = true/false`, `STREAM = true/false`).
            for write_dec in [true, false] {
                let dec_buf = sweep_dec_buf.prepare_filled(row_b, misalign, 0x77);
                let dst_u = sweep_dst_buf.prepare_pixels(tw, misalign);
                // SAFETY: Input/output slices match `tw`/`row_b`; `misalign == 0`
                // guarantees 64-byte alignment when `do_stream` is `true`.
                unsafe {
                    match (do_stream, write_dec) {
                        (true, true) => kernel.row_up_subgreen_bgr3_to_bgra::<true, false, true>(
                            &up_s, &bgr0_s, dec_buf, &alp1_s, 0, dst_u,
                        ),
                        (true, false) => kernel.row_up_subgreen_bgr3_to_bgra::<true, false, false>(
                            &up_s,
                            &bgr0_s,
                            &mut [],
                            &alp1_s,
                            0,
                            dst_u,
                        ),
                        (false, true) => kernel.row_up_subgreen_bgr3_to_bgra::<false, false, true>(
                            &up_s, &bgr0_s, dec_buf, &alp1_s, 0, dst_u,
                        ),
                        (false, false) => kernel
                            .row_up_subgreen_bgr3_to_bgra::<false, false, false>(
                                &up_s,
                                &bgr0_s,
                                &mut [],
                                &alp1_s,
                                0,
                                dst_u,
                            ),
                    }
                }
                kernel.fence_stream();
                let ctx = format!(
                    "[{tier_name}] sweep fused up var tw={tw} stream={stream} wd={write_dec}"
                );
                // SAFETY: `row_up_subgreen_bgr3_to_bgra` initialized all `tw` pixels above.
                let dst = unsafe { sweep_dst_buf.assume_init_pixels_and_check_guards(&ctx) };
                assert_eq!(dst, &raw1[..], "{ctx}");
                let dec_checked = sweep_dec_buf.check_guards(&ctx);
                if write_dec {
                    assert_eq!(dec_checked, bgr1_s.as_slice(), "{ctx} cur_dec");
                } else {
                    assert!(
                        dec_checked.iter().all(|&b| b == 0x77),
                        "{ctx}: touched cur_dec when wd=false"
                    );
                }

                let ca_up = if tw.is_multiple_of(2) { 0x00u8 } else { 0x9Du8 };
                let dec_buf = sweep_dec_buf.prepare_filled(row_b, misalign, 0x77);
                let dst_u = sweep_dst_buf.prepare_pixels(tw, misalign);
                // SAFETY: Input/output slices match `tw`/`row_b`; `misalign == 0`
                // guarantees 64-byte alignment when `do_stream` is `true`.
                unsafe {
                    match (do_stream, write_dec) {
                        (true, true) => kernel.row_up_subgreen_bgr3_to_bgra::<true, true, true>(
                            &up_s,
                            &bgr0_s,
                            dec_buf,
                            &[],
                            ca_up,
                            dst_u,
                        ),
                        (true, false) => kernel.row_up_subgreen_bgr3_to_bgra::<true, true, false>(
                            &up_s,
                            &bgr0_s,
                            &mut [],
                            &[],
                            ca_up,
                            dst_u,
                        ),
                        (false, true) => kernel.row_up_subgreen_bgr3_to_bgra::<false, true, true>(
                            &up_s,
                            &bgr0_s,
                            dec_buf,
                            &[],
                            ca_up,
                            dst_u,
                        ),
                        (false, false) => kernel
                            .row_up_subgreen_bgr3_to_bgra::<false, true, false>(
                                &up_s,
                                &bgr0_s,
                                &mut [],
                                &[],
                                ca_up,
                                dst_u,
                            ),
                    }
                }
                kernel.fence_stream();
                let ctx = format!(
                    "[{tier_name}] sweep fused up const tw={tw} stream={stream} wd={write_dec}"
                );
                // SAFETY: `row_up_subgreen_bgr3_to_bgra` initialized all `tw` pixels above.
                let dst = unsafe { sweep_dst_buf.assume_init_pixels_and_check_guards(&ctx) };
                for (got, exp) in dst.iter().zip(&raw1) {
                    assert_eq!(*got, Vec4u8(exp.0, exp.1, exp.2, ca_up), "{ctx}");
                }
                let dec_checked = sweep_dec_buf.check_guards(&ctx);
                if write_dec {
                    assert_eq!(dec_checked, bgr1_s.as_slice(), "{ctx} cur_dec");
                }
            }
        }
        kernel.fence_stream();

        let (mut o_s, mut o_a) = (vec![0xAAu8; row_b], vec![0xAAu8; row_b]);
        let m0_s = select_and_filter_row(ScalarKernel, 0, &bgr0_s, &[], &mut o_s);
        let m0_a = select_and_filter_row(kernel, 0, &bgr0_a, &[], &mut o_a);
        assert_eq!(m0_a, m0_s, "[{tier_name}] sweep sel r0 mode tw={tw}");
        assert_eq!(o_a, o_s, "[{tier_name}] sweep sel r0 out tw={tw}");

        let m1_s = select_and_filter_row(ScalarKernel, 1, &bgr1_s, &bgr0_s, &mut o_s);
        let m1_a = select_and_filter_row(kernel, 1, &bgr1_a, &bgr0_a, &mut o_a);
        assert_eq!(m1_a, m1_s, "[{tier_name}] sweep sel r1 mode tw={tw}");
        assert_eq!(o_a, o_s, "[{tier_name}] sweep sel r1 out tw={tw}");

        // Force each predictor (`0=None`, `1=Sub`, `2=Up`, `3=SubUp`) and
        // exact ties at 0 (`zeros`) to verify strict `<` tie-breaking.
        let zeros = vec![0u8; row_b];
        let (mut z_s, mut z_a) = (vec![0xEEu8; row_b], vec![0xEEu8; row_b]);
        assert_eq!(select_and_filter_row(kernel, 0, &zeros, &[], &mut z_a), 0);
        assert_eq!(z_a, zeros);
        assert_eq!(
            select_and_filter_row(kernel, 1, &zeros, &zeros, &mut z_a),
            0
        );
        assert_eq!(z_a, zeros);

        // Constant non-zero row over zero prev -> Sub wins (`cost_sub = 3*v < cost_none = row_b*v`)
        // and equals SubUp (`Sub == SubUp`), so strict `<` must pick `1` (`Sub`).
        let const_row = vec![5u8; row_b];
        let p_cs = select_and_filter_row(ScalarKernel, 1, &const_row, &zeros, &mut z_s);
        let p_ca = select_and_filter_row(kernel, 1, &const_row, &zeros, &mut z_a);
        assert_eq!(p_ca, p_cs, "[{tier_name}] tie Sub==SubUp tw={tw}");
        assert_eq!(z_a, z_s, "[{tier_name}] tie Sub==SubUp out tw={tw}");

        // Identical cur == prev -> Up == SubUp == 0 < None/Sub, strict `<` picks `2` (`Up`).
        let p_us = select_and_filter_row(ScalarKernel, 1, &bgr0_s, &bgr0_s, &mut z_s);
        let p_ua = select_and_filter_row(kernel, 1, &bgr0_a, &bgr0_a, &mut z_a);
        assert_eq!(p_ua, p_us, "[{tier_name}] tie Up==SubUp==0 tw={tw}");
        assert_eq!(z_a, z_s, "[{tier_name}] tie Up==SubUp==0 out tw={tw}");

        // Linear ramp shifted by constant delta from prev -> `Up` is constant,
        // so `SubUp` wins (`3`) for `tw >= 2`.
        let ramp_prev: Vec<u8> = (0..row_b).map(|j| ((j * 7) & 0xFF) as u8).collect();
        let ramp_cur: Vec<u8> = ramp_prev.iter().map(|&b| b.wrapping_add(11)).collect();
        let p_sus = select_and_filter_row(ScalarKernel, 1, &ramp_cur, &ramp_prev, &mut z_s);
        let p_sua = select_and_filter_row(kernel, 1, &ramp_cur, &ramp_prev, &mut z_a);
        assert_eq!(p_sua, p_sus, "[{tier_name}] SubUp winner tw={tw}");
        assert_eq!(z_a, z_s, "[{tier_name}] SubUp winner out tw={tw}");
    }

    // `i8::MIN` (`0x80` = `-128`) capped-SAD cost must equal `8` across all backends
    // (covers 16B, 32B, and 64B SIMD loops, >31-vector u8 accumulator flushes, and scalar tails).
    let min_bytes = [0x80u8; 73];
    let zero_bytes = [0u8; 73];
    let mut min_dst = [0u8; 73];
    let (min_none, min_sub) = kernel.row_sub3_forward_and_costs(&min_bytes, &mut min_dst);
    assert_eq!(
        min_none,
        73 * 8,
        "[{tier_name}] i8::MIN row0 none capped cost"
    );
    assert_eq!(min_sub, 3 * 8, "[{tier_name}] i8::MIN row0 sub capped cost");
    assert_eq!(
        kernel.row_up_forward_and_costs_all4(&min_bytes, &zero_bytes, &mut min_dst),
        [73 * 8, 3 * 8, 73 * 8, 3 * 8],
        "[{tier_name}] i8::MIN all4 capped cost"
    );
    assert_eq!(min_dst, min_bytes, "[{tier_name}] i8::MIN up out");
    // Exhaustive `0..=255` byte values spanning multiple 31-vector chunks (`1,024 B`,
    // `256 B` under Miri covering all 256 byte values across multi-vector SIMD loops).
    let all_len = if cfg!(miri) { 256usize } else { 1024usize };
    let all_bytes: Vec<u8> = (0..all_len).map(|i| (i & 0xFF) as u8).collect();
    let prev_bytes: Vec<u8> = (0..all_len).map(|i| ((i * 37) & 0xFF) as u8).collect();
    let (mut dst_a, mut dst_s) = (vec![0u8; all_len], vec![0u8; all_len]);
    assert_eq!(
        kernel.row_sub3_forward_and_costs(&all_bytes, &mut dst_a),
        ScalarKernel.row_sub3_forward_and_costs(&all_bytes, &mut dst_s),
        "[{tier_name}] all-256 multi-chunk row0 capped cost"
    );
    assert_eq!(dst_a, dst_s, "[{tier_name}] all-256 multi-chunk row0 out");
    assert_eq!(
        kernel.row_up_forward_and_costs_all4(&all_bytes, &prev_bytes, &mut dst_a),
        ScalarKernel.row_up_forward_and_costs_all4(&all_bytes, &prev_bytes, &mut dst_s),
        "[{tier_name}] all-256 multi-chunk all4 capped cost"
    );
    assert_eq!(dst_a, dst_s, "[{tier_name}] all-256 multi-chunk all4 out");
    assert_eq!(
        kernel.is_constant_plane(&[]),
        None,
        "[{tier_name}] empty plane"
    );
}

#[inline(always)]
fn verify_diff_and_scan_kernel_matches_scalar<K: RowKernel>(kernel: K, tier_name: &str) {
    // `diff_and_update_row` parity across edge widths (including alpha-only and
    // per-position RGB perturbations across SIMD vector boundaries).
    let diff_edge_widths: &[usize] = if cfg!(miri) {
        // Subsumed by `diff_widths` below under Miri; keep non-empty interior check on 33.
        &[33]
    } else {
        &[1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 128]
    };
    for &tw in diff_edge_widths {
        let base: Vec<Vec4u8> = (0..tw)
            .map(|i| Vec4u8(i as u8, (i * 3) as u8, (i * 7) as u8, (i * 11) as u8))
            .collect();
        let scan_positions: Vec<usize> = if cfg!(miri) {
            vec![0, tw - 1]
        } else {
            vec![0, tw / 2, tw - 1]
        };
        for pos in scan_positions {
            for alpha_only in [false, true] {
                let mut mutated = base.clone();
                if alpha_only {
                    mutated[pos].3 ^= 0x80;
                } else {
                    mutated[pos].1 ^= 0x55;
                }
                let p = mutated.as_ptr();
                // SAFETY: `mutated` outlives `bp`.
                let bp = unsafe { BufferPointer::new(&p, tw) };

                let mut s_xrgb = base.clone();
                let mut a_xrgb = base.clone();
                assert_eq!(
                    kernel.diff_and_update_row::<false>(bp, &mut a_xrgb),
                    ScalarKernel.diff_and_update_row::<false>(bp, &mut s_xrgb),
                    "[{tier_name}] diff_and_update_row<false> tw={tw} pos={pos} alpha_only={alpha_only}"
                );
                assert_eq!(a_xrgb, s_xrgb, "[{tier_name}] xrgb shadow tw={tw}");

                let mut s_argb = base.clone();
                let mut a_argb = base.clone();
                assert_eq!(
                    kernel.diff_and_update_row::<true>(bp, &mut a_argb),
                    ScalarKernel.diff_and_update_row::<true>(bp, &mut s_argb),
                    "[{tier_name}] diff_and_update_row<true> tw={tw} pos={pos} alpha_only={alpha_only}"
                );
                assert_eq!(a_argb, s_argb, "[{tier_name}] argb shadow tw={tw}");
            }
        }
        if tw >= 20 {
            // Interior scattered diffs crossing 4-, 8-, and 16-pixel SIMD
            // boundaries with unchanged prefix and suffix pixels.
            for (p0, p1) in [(1, 1), (3, 17), (5, tw - 4), (15, 16)] {
                let mut mutated = base.clone();
                mutated[p0].0 ^= 0x21;
                mutated[p1].2 ^= 0x42;
                let p = mutated.as_ptr();
                // SAFETY: `mutated` outlives `bp`.
                let bp = unsafe { BufferPointer::new(&p, tw) };
                let mut s_xrgb = base.clone();
                let mut a_xrgb = base.clone();
                let exp_span = ScalarKernel.diff_and_update_row::<false>(bp, &mut s_xrgb);
                let got_span = kernel.diff_and_update_row::<false>(bp, &mut a_xrgb);
                assert_eq!(exp_span, Some((p0, p1 + 1)));
                assert_eq!(
                    got_span, exp_span,
                    "[{tier_name}] interior span tw={tw} ({p0}..={p1})"
                );
                assert_eq!(a_xrgb, s_xrgb);
            }
        }
    }

    // Exhaustive `diff_and_update_row::<false/true>` sweep across every width
    // `0..=256` and `300` (compact subset under Miri), covering clean rows,
    // single-pixel RGB and alpha-only diffs across all 1/4/8/16/32/64 vector
    // boundaries, and multi-chunk dirty spans.
    let diff_widths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 16, 17, 33, 64, 65]
    } else {
        (0..=256usize).chain([300]).collect()
    };
    for tw in diff_widths {
        let base: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 37 + tw * 13 + 5) as u32;
                Vec4u8(
                    ((k * 11 + 3) & 0xFF) as u8,
                    ((k * 23 + 17) & 0xFF) as u8,
                    ((k * 41 + 9) & 0xFF) as u8,
                    ((k * 19 + 7) & 0xFF) as u8,
                )
            })
            .collect();
        let p_base = base.as_ptr();
        // SAFETY: `base` outlives `bp_base`.
        let bp_base = unsafe { BufferPointer::new(&p_base, tw) };

        let mut sh_s = base.clone();
        let mut sh_k = base.clone();
        assert_eq!(
            kernel.diff_and_update_row::<false>(bp_base, &mut sh_k),
            None,
            "[{tier_name}] clean xrgb tw={tw}"
        );
        assert_eq!(
            kernel.diff_and_update_row::<true>(bp_base, &mut sh_k),
            None,
            "[{tier_name}] clean argb tw={tw}"
        );
        assert_eq!(sh_k, base, "[{tier_name}] clean mutated shadow tw={tw}");
        if tw == 0 {
            continue;
        }

        let probe_positions: Vec<usize> = if cfg!(miri) {
            vec![0, 15, 16, 63, tw - 1]
        } else {
            vec![0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, tw - 1]
        };
        for &pos in &probe_positions {
            if pos >= tw {
                continue;
            }
            // Alpha-only diff at `pos`.
            let mut alt_a = base.clone();
            alt_a[pos].3 ^= 0xA5;
            let pa = alt_a.as_ptr();
            // SAFETY: `alt_a` outlives `bpa`.
            let bpa = unsafe { BufferPointer::new(&pa, tw) };
            sh_s.clone_from(&base);
            sh_k.clone_from(&base);
            assert_eq!(
                kernel.diff_and_update_row::<false>(bpa, &mut sh_k),
                ScalarKernel.diff_and_update_row::<false>(bpa, &mut sh_s),
                "[{tier_name}] alpha-only xrgb span tw={tw} pos={pos}"
            );
            assert_eq!(
                sh_k, base,
                "[{tier_name}] alpha-only xrgb must not write shadow tw={tw} pos={pos}"
            );
            assert_eq!(
                kernel.diff_and_update_row::<true>(bpa, &mut sh_k),
                ScalarKernel.diff_and_update_row::<true>(bpa, &mut sh_s),
                "[{tier_name}] alpha-only argb span tw={tw} pos={pos}"
            );
            assert_eq!(
                sh_k, sh_s,
                "[{tier_name}] alpha-only argb shadow tw={tw} pos={pos}"
            );

            // Single-pixel RGB diff at `pos`.
            let mut alt_rgb = base.clone();
            alt_rgb[pos].0 ^= 0x5A;
            let pr = alt_rgb.as_ptr();
            // SAFETY: `alt_rgb` outlives `bpr`.
            let bpr = unsafe { BufferPointer::new(&pr, tw) };
            sh_s.clone_from(&base);
            sh_k.clone_from(&base);
            assert_eq!(
                kernel.diff_and_update_row::<false>(bpr, &mut sh_k),
                ScalarKernel.diff_and_update_row::<false>(bpr, &mut sh_s),
                "[{tier_name}] single-px xrgb span tw={tw} pos={pos}"
            );
            assert_eq!(
                sh_k, sh_s,
                "[{tier_name}] single-px xrgb shadow tw={tw} pos={pos}"
            );
            sh_s.clone_from(&base);
            sh_k.clone_from(&base);
            assert_eq!(
                kernel.diff_and_update_row::<true>(bpr, &mut sh_k),
                ScalarKernel.diff_and_update_row::<true>(bpr, &mut sh_s),
                "[{tier_name}] single-px argb span tw={tw} pos={pos}"
            );
            assert_eq!(
                sh_k, sh_s,
                "[{tier_name}] single-px argb shadow tw={tw} pos={pos}"
            );
        }

        // Multi-chunk dirty spans crossing 16/32/64/128/256-px boundaries,
        // including an unrelated alpha-only diff in a clean outer chunk
        // under `HAS_ALPHA = false`.
        let span_pairs: Vec<(usize, usize)> = if cfg!(miri) {
            vec![(0, tw - 1), (15, 64.min(tw - 1))]
        } else {
            vec![
                (0, tw - 1),
                (1, tw.saturating_sub(2)),
                (7, 33.min(tw - 1)),
                (15, 65.min(tw - 1)),
                (31, 129.min(tw - 1)),
                (63, 255.min(tw - 1)),
            ]
        };
        for (p0, p1) in span_pairs {
            if p0 > p1 || p1 >= tw {
                continue;
            }
            let mut alt = base.clone();
            alt[p0].1 ^= 0x3C;
            alt[p1].2 ^= 0xC3;
            if p0 >= 16 {
                // Alpha-only perturbation in an earlier clean 16-px chunk
                // must remain ignored under `HAS_ALPHA = false`.
                alt[0].3 ^= 0x77;
            }
            let pa = alt.as_ptr();
            // SAFETY: `alt` outlives `bpa`.
            let bpa = unsafe { BufferPointer::new(&pa, tw) };
            sh_s.clone_from(&base);
            sh_k.clone_from(&base);
            let exp_xrgb = ScalarKernel.diff_and_update_row::<false>(bpa, &mut sh_s);
            let got_xrgb = kernel.diff_and_update_row::<false>(bpa, &mut sh_k);
            assert_eq!(
                got_xrgb, exp_xrgb,
                "[{tier_name}] multi-chunk xrgb span tw={tw} ({p0}..={p1})"
            );
            for j in 0..tw {
                assert_eq!(
                    (sh_k[j].0, sh_k[j].1, sh_k[j].2),
                    (sh_s[j].0, sh_s[j].1, sh_s[j].2),
                    "[{tier_name}] multi-chunk xrgb rgb tw={tw} ({p0}..={p1}) px={j}"
                );
            }

            sh_s.clone_from(&base);
            sh_k.clone_from(&base);
            let exp_argb = ScalarKernel.diff_and_update_row::<true>(bpa, &mut sh_s);
            let got_argb = kernel.diff_and_update_row::<true>(bpa, &mut sh_k);
            assert_eq!(
                got_argb, exp_argb,
                "[{tier_name}] multi-chunk argb span tw={tw} ({p0}..={p1})"
            );
            assert_eq!(
                sh_k, sh_s,
                "[{tier_name}] multi-chunk argb shadow tw={tw} ({p0}..={p1})"
            );
        }
    }

    let scan_widths: &[usize] = if cfg!(miri) {
        &[1, 16, 17, 64, 65]
    } else {
        &[1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 128]
    };
    let mut scan_dst_s = GuardedUninitBuf::new();
    let mut scan_dst_k = GuardedUninitBuf::new();
    for &tw in scan_widths {
        // `copy_and_scan_row` parity with `ScalarKernel` across solid,
        // garbage-X, translucent, and single-pixel diff inputs.
        let first_opq = u32::from_ne_bytes([0x12, 0x34, 0x56, 0xFF]);
        let first_tr = u32::from_ne_bytes([0x12, 0x34, 0x56, 0x80]);
        let mut row_xrgb = vec![0u8; tw * 4];
        for (i, px) in row_xrgb.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [0x12, 0x34, 0x56, (i.wrapping_mul(29) & 0xFF) as u8];
        }
        // SAFETY: `row_xrgb` is readable and `scan_dst_s` is exclusively writable for `tw * 4` bytes.
        let r_s = unsafe {
            ScalarKernel.copy_and_scan_row::<false>(
                row_xrgb.as_ptr(),
                scan_dst_s.prepare_bytes(tw * 4, 0).as_mut_ptr().cast(),
                tw,
                first_opq,
            )
        };
        // SAFETY: `row_xrgb` is readable and `scan_dst_k` is exclusively writable for `tw * 4` bytes.
        let r_k = unsafe {
            kernel.copy_and_scan_row::<false>(
                row_xrgb.as_ptr(),
                scan_dst_k.prepare_bytes(tw * 4, 4).as_mut_ptr().cast(),
                tw,
                first_opq,
            )
        };
        assert_eq!(r_s, (true, true));
        assert_eq!(
            r_k, r_s,
            "[{tier_name}] copy_and_scan_row xrgb solid tw={tw}"
        );
        let ctx = format!("[{tier_name}] copy_and_scan_row raw X bytes tw={tw}");
        // SAFETY: `copy_and_scan_row` initialized all `tw * 4` bytes above.
        let got_xrgb = unsafe { scan_dst_k.assume_init_bytes_and_check_guards(&ctx) };
        assert_eq!(got_xrgb, row_xrgb.as_slice(), "{ctx}");

        let mut row_argb = vec![0u8; tw * 4];
        for px in row_argb.as_chunks_mut::<4>().0 {
            *px = [0x12, 0x34, 0x56, 0xFF];
        }
        let scan_positions: Vec<usize> = if cfg!(miri) {
            vec![0, tw - 1]
        } else {
            vec![0, tw / 2, tw - 1]
        };
        for pos in scan_positions {
            let mut alt = row_argb.clone();
            alt[pos * 4 + 3] = 0xFE;
            // SAFETY: `alt` is readable and `scan_dst_s` is exclusively writable for `tw * 4` bytes.
            let r_s = unsafe {
                ScalarKernel.copy_and_scan_row::<true>(
                    alt.as_ptr(),
                    scan_dst_s.prepare_bytes(tw * 4, 0).as_mut_ptr().cast(),
                    tw,
                    first_opq,
                )
            };
            // SAFETY: `alt` is readable and `scan_dst_k` is exclusively writable for `tw * 4` bytes.
            let r_k = unsafe {
                kernel.copy_and_scan_row::<true>(
                    alt.as_ptr(),
                    scan_dst_k.prepare_bytes(tw * 4, 4).as_mut_ptr().cast(),
                    tw,
                    first_opq,
                )
            };
            assert_eq!(r_s, (false, false));
            assert_eq!(
                r_k, r_s,
                "[{tier_name}] copy_and_scan_row argb fe tw={tw} pos={pos}"
            );
            let ctx = format!("[{tier_name}] copy_and_scan_row argb fe tw={tw} pos={pos}");
            // SAFETY: `copy_and_scan_row` initialized all `tw * 4` bytes above.
            let got_fe = unsafe { scan_dst_k.assume_init_bytes_and_check_guards(&ctx) };
            assert_eq!(got_fe, alt.as_slice(), "{ctx}");

            alt[pos * 4 + 3] = 0xFF;
            alt[pos * 4] ^= 0x01;
            // SAFETY: `alt` is readable and `scan_dst_s` is exclusively writable for `tw * 4` bytes.
            let r_s = unsafe {
                ScalarKernel.copy_and_scan_row::<true>(
                    alt.as_ptr(),
                    scan_dst_s.prepare_bytes(tw * 4, 0).as_mut_ptr().cast(),
                    tw,
                    first_opq,
                )
            };
            // SAFETY: `alt` is readable and `scan_dst_k` is exclusively writable for `tw * 4` bytes.
            let r_k = unsafe {
                kernel.copy_and_scan_row::<true>(
                    alt.as_ptr(),
                    scan_dst_k.prepare_bytes(tw * 4, 4).as_mut_ptr().cast(),
                    tw,
                    first_opq,
                )
            };
            assert_eq!(r_s, (false, true));
            assert_eq!(
                r_k, r_s,
                "[{tier_name}] copy_and_scan_row argb rgb diff tw={tw} pos={pos}"
            );
            let ctx = format!("[{tier_name}] copy_and_scan_row argb rgb diff tw={tw} pos={pos}");
            // SAFETY: `copy_and_scan_row` initialized all `tw * 4` bytes above.
            let got_rgb = unsafe { scan_dst_k.assume_init_bytes_and_check_guards(&ctx) };
            assert_eq!(got_rgb, alt.as_slice(), "{ctx}");
        }
        let mut row_tr = vec![0u8; tw * 4];
        for px in row_tr.as_chunks_mut::<4>().0 {
            *px = [0x12, 0x34, 0x56, 0x80];
        }
        // SAFETY: `row_tr` is readable and `scan_dst_s` is exclusively writable for `tw * 4` bytes.
        let r_s = unsafe {
            ScalarKernel.copy_and_scan_row::<true>(
                row_tr.as_ptr(),
                scan_dst_s.prepare_bytes(tw * 4, 0).as_mut_ptr().cast(),
                tw,
                first_tr,
            )
        };
        // SAFETY: `row_tr` is readable and `scan_dst_k` is exclusively writable for `tw * 4` bytes.
        let r_k = unsafe {
            kernel.copy_and_scan_row::<true>(
                row_tr.as_ptr(),
                scan_dst_k.prepare_bytes(tw * 4, 4).as_mut_ptr().cast(),
                tw,
                first_tr,
            )
        };
        assert_eq!(r_s, (true, false));
        assert_eq!(
            r_k, r_s,
            "[{tier_name}] copy_and_scan_row argb solid tr tw={tw}"
        );
        let ctx = format!("[{tier_name}] copy_and_scan_row argb solid tr tw={tw}");
        // SAFETY: `copy_and_scan_row` initialized all `tw * 4` bytes above.
        let got_tr = unsafe { scan_dst_k.assume_init_bytes_and_check_guards(&ctx) };
        assert_eq!(got_tr, row_tr.as_slice(), "{ctx}");
    }
}

#[inline(always)]
fn verify_chroma_bleed_kernel_matches_scalar<K: RowKernel>(kernel: K, tier_name: &str) {
    let check_pair = |label: &str, r0: &[Vec4u8], r1: &[Vec4u8]| {
        let tw = r0.len();
        assert_eq!(r1.len(), tw);
        // SAFETY: `r0` and `r1` each have `tw` initialized pixels.
        let got = unsafe { kernel.has_chroma_bleed_2x2_row_pair(r0.as_ptr(), r1.as_ptr(), tw) };
        // SAFETY: `r0` and `r1` each have `tw` initialized pixels.
        let exp =
            unsafe { ScalarKernel.has_chroma_bleed_2x2_row_pair(r0.as_ptr(), r1.as_ptr(), tw) };
        assert_eq!(
            got, exp,
            "[{tier_name}] has_chroma_bleed_2x2_row_pair mismatch on {label} (tw={tw})"
        );
    };

    let base = Vec4u8(128, 128, 128, 0xFF);
    let u_below = Vec4u8(241, 128, 127, 0x11); // u = 340 (< 341), v = -116
    let u_hit = Vec4u8(242, 128, 129, 0x22); // u = 341 (>= 341), v = -111
    let v_below = Vec4u8(127, 128, 217, 0x33); // v = 268 (< 269), u = -92
    let v_hit = Vec4u8(129, 128, 218, 0x44); // v = 269 (>= 269), u = -87

    let widths: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 5, 16, 17, 33, 69]
    } else {
        &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 24, 31, 32, 33, 48, 63, 64, 65,
            69, 128, 133, 255, 256,
        ]
    };

    for &tw in widths {
        let mut r0 = vec![base; tw];
        let mut r1 = vec![base; tw];
        // Alpha-only extreme variations must never trigger.
        for x in 0..tw {
            r0[x].3 = if (x & 1) == 0 { 0x00 } else { 0xFF };
            r1[x].3 = if (x & 1) == 0 { 0xFF } else { 0x00 };
        }
        check_pair("alpha_only", &r0, &r1);

        // Trailing odd pixel outside aligned `2x2` blocks must be ignored.
        if (tw & 1) == 1 {
            r0[tw - 1] = Vec4u8(255, 0, 0, 0xFF);
            r1[tw - 1] = Vec4u8(0, 255, 0, 0xFF);
            check_pair("odd_tail_ignored", &r0, &r1);
            r0[tw - 1] = base;
            r1[tw - 1] = base;
        }

        // Exact threshold boundaries at start, middle, and final `2x2` block.
        let w2 = tw & !1;
        if w2 >= 2 {
            let positions: Vec<usize> = if cfg!(miri) {
                vec![0usize, w2 - 2]
            } else {
                vec![0usize, (w2 / 2) & !1, w2 - 2]
            };
            for &bx in &positions {
                for (lbl, px, corner) in [
                    ("u_below_tl", u_below, 0),
                    ("u_hit_tr", u_hit, 1),
                    ("v_below_bl", v_below, 2),
                    ("v_hit_br", v_hit, 3),
                ] {
                    match corner {
                        0 => r0[bx] = px,
                        1 => r0[bx + 1] = px,
                        2 => r1[bx] = px,
                        _ => r1[bx + 1] = px,
                    }
                    check_pair(lbl, &r0, &r1);
                    r0[bx] = base;
                    r0[bx + 1] = base;
                    r1[bx] = base;
                    r1[bx + 1] = base;
                }
            }
        }
    }

    // Pseudo-random multi-width fuzzing across all SIMD chunk and tail boundaries.
    let mut rng = 0xC40A_B1EE_D261_0001u64;
    let fuzz_widths: &[usize] = if cfg!(miri) {
        &[2, 17, 69]
    } else {
        &[2, 3, 4, 6, 7, 8, 10, 15, 16, 18, 31, 32, 33, 69, 133, 256]
    };
    for &tw in fuzz_widths {
        let mut r0 = Vec::with_capacity(tw);
        let mut r1 = Vec::with_capacity(tw);
        for _ in 0..tw {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Low-chroma jitter that occasionally spikes near the threshold.
            let b0 = 100u8.wrapping_add(((rng >> 56) % 60) as u8);
            let g0 = 110u8.wrapping_add(((rng >> 48) % 60) as u8);
            let r0c = 105u8.wrapping_add(((rng >> 40) % 60) as u8);
            let a0 = (rng >> 32) as u8;
            r0.push(Vec4u8(b0, g0, r0c, a0));
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b1 = 100u8.wrapping_add(((rng >> 56) % 60) as u8);
            let g1 = 110u8.wrapping_add(((rng >> 48) % 60) as u8);
            let r1c = 105u8.wrapping_add(((rng >> 40) % 60) as u8);
            let a1 = (rng >> 32) as u8;
            r1.push(Vec4u8(b1, g1, r1c, a1));
        }
        check_pair("fuzz_mild", &r0, &r1);
        if tw >= 2 {
            // Inject a spike in the last aligned `2x2` block to exercise tail exit.
            r1[(tw & !1) - 1] = Vec4u8(250, 20, 20, 0xFF);
            check_pair("fuzz_tail_hit", &r0, &r1);
        }
    }
}

#[inline(always)]
fn verify_bimodal_kernel_matches_scalar<K: RowKernel>(kernel: K, tier_name: &str) {
    let check_row = |label: &str, row: &[Vec4u8]| {
        let tw = row.len();
        let row_bp = BufferPointer::from_slice(row);
        let got = kernel.scan_bimodal_row(row_bp);
        let exp = ScalarKernel.scan_bimodal_row(row_bp);
        assert_eq!(
            got, exp,
            "[{tier_name}] scan_bimodal_row mismatch on {label} (tw={tw})"
        );
    };

    // 1. Exhaustive widths `2..=129` across alternating sharp/smooth,
    //    all-smooth, all-sharp, and pseudo-random multi-band rows.
    let mut rng = 0xB10D_A17E_575A_FE01u64;
    let bimodal_widths: Vec<usize> = if cfg!(miri) {
        vec![2, 5, 16, 17, 33, 64, 65]
    } else {
        (2..=129usize).collect()
    };
    for tw in bimodal_widths {
        let mut smooth_row = Vec::with_capacity(tw);
        let mut sharp_row = Vec::with_capacity(tw);
        let mut alt_row = Vec::with_capacity(tw);
        let mut rand_row = Vec::with_capacity(tw);
        let mut r_b = 100u8;
        let mut r_g = 120u8;
        let mut r_r = 140u8;
        for x in 0..tw {
            let a = ((x * 53 + tw * 17) & 0xFF) as u8;
            smooth_row.push(Vec4u8(
                (20 + (x * 2) % 200) as u8,
                (40 + x % 180) as u8,
                (60 + (x * 3) % 190) as u8,
                a,
            ));
            let hi = if x % 2 == 0 { 10u8 } else { 220u8 };
            sharp_row.push(Vec4u8(hi, hi, hi, a));
            let alt_v = if (x % 4) < 2 { 30u8 } else { 190u8 };
            alt_row.push(Vec4u8(alt_v, 100, 100, a));

            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mode = (rng >> 56) & 7;
            let step = match mode {
                0..=3 => ((rng >> 48) & 3) as i16,
                4 | 5 => 4 + (((rng >> 48) % 36) as i16),
                _ => 40 + (((rng >> 48) % 80) as i16),
            };
            let sign = if ((rng >> 40) & 1) == 0 { 1 } else { -1 };
            match (rng >> 32) % 3 {
                0 => r_b = (i16::from(r_b) + sign * step).clamp(0, 255) as u8,
                1 => r_g = (i16::from(r_g) + sign * step).clamp(0, 255) as u8,
                _ => r_r = (i16::from(r_r) + sign * step).clamp(0, 255) as u8,
            }
            rand_row.push(Vec4u8(r_b, r_g, r_r, (rng >> 24) as u8));
        }
        check_row("smooth", &smooth_row);
        check_row("sharp_all", &sharp_row);
        check_row("alt_runs", &alt_row);
        check_row("rand", &rand_row);
    }

    // 2. Exact delta boundaries (`0, 1, 2, 3, 4, 39, 40, 41, 127, 128, 255`)
    //    on B, G, R independently plus alpha-only jumps (alpha must be ignored!).
    for ch in 0..4usize {
        let mut row = Vec::with_capacity(64);
        let mut cur = [128u8, 128, 128, 0];
        row.push(Vec4u8(cur[0], cur[1], cur[2], cur[3]));
        for &d in &[
            0u8, 1, 2, 3, 4, 39, 40, 41, 127, 128, 255, 40, 40, 3, 40, 39, 4, 3,
        ] {
            cur[ch] = if cur[ch] >= d {
                cur[ch] - d
            } else {
                cur[ch].saturating_add(d)
            };
            // Also scramble alpha on every step when testing RGB channels.
            if ch < 3 {
                cur[3] = cur[3].wrapping_add(97);
            }
            row.push(Vec4u8(cur[0], cur[1], cur[2], cur[3]));
        }
        check_row("channel_boundaries", &row);
    }

    // 3. Sharp edge-run carry across every SIMD chunk boundary (`4, 8, 16, 32, 64`),
    //    both merged (`sharp[k-1] && sharp[k]`) and split (`sharp[k-1] && !sharp[k] && sharp[k+1]`).
    let seam_list: &[usize] = if cfg!(miri) {
        &[4, 8, 17, 33]
    } else {
        &[4, 5, 8, 9, 16, 17, 32, 33, 64, 65]
    };
    for &seam in seam_list {
        for gap in [0usize, 1] {
            let tw = seam + 19;
            let mut row = vec![Vec4u8(100, 100, 100, 0xFF); tw];
            // Pair `seam` is `(row[seam - 1], row[seam])`.
            row[seam - 1] = Vec4u8(100, 100, 100, 0xFF);
            row[seam] = Vec4u8(200, 100, 100, 0xFF); // sharp at pair `seam`
            if gap == 0 {
                row[seam + 1] = Vec4u8(100, 100, 100, 0xFF); // sharp at pair `seam + 1` (same run!)
            } else {
                row[seam + 1] = Vec4u8(200, 100, 100, 0xFF); // smooth at pair `seam + 1`
                row[seam + 2] = Vec4u8(100, 100, 100, 0xFF); // sharp at pair `seam + 2` (new run!)
            }
            check_row("chunk_seam_run", &row);
        }
    }
}

#[inline(always)]
fn verify_scroll_kernel_matches_scalar<K: RowKernel>(kernel: K, tier_name: &str) {
    // 1. 16-pixel (`64 B`) scroll strip activity, curr hash, prev hash, and
    //    `score_strip_row` parity across `HAS_ALPHA = false / true`, unaligned
    //    offsets, solid/uniform, alpha-only, single-pixel diff, and `ok`
    //    threshold boundaries (`11` vs `12`).
    let mut curr_raw = vec![0u8; 256];
    let mut prev_raw = vec![0u8; 256];
    let mut prev_dst_raw = vec![0u8; 256];
    let textured: [Vec4u8; 16] = std::array::from_fn(|i| {
        let k = (i * 37 + 13) as u8;
        Vec4u8(
            k.wrapping_mul(3),
            k.wrapping_add(71),
            k.wrapping_mul(11),
            0x80u8.wrapping_add((i * 7) as u8),
        )
    });
    let solid = [Vec4u8(0x2A, 0x54, 0x7E, 0xFF); 16];

    let check_probes = |curr_px: &[Vec4u8; 16], prev_px: &[Vec4u8; 16], off: usize, tag: &str| {
        let mut cbuf = [0u8; 128];
        let mut pbuf = [0u8; 128];
        cbuf[off..off + 64].copy_from_slice(bytemuck::bytes_of(curr_px));
        pbuf[off..off + 64].copy_from_slice(bytemuck::bytes_of(prev_px));
        let cp = cbuf.as_ptr().wrapping_add(off).cast::<Vec4u8>();
        let pp = pbuf.as_ptr().wrapping_add(off).cast::<Vec4u8>();

        // SAFETY: `cp` and `pp` each point to 16 initialized `Vec4u8` pixels (`off + 64 <= 128`).
        let (act_s0, act_k0) = unsafe {
            (
                ScalarKernel.probe_strip_activity::<false>(cp, pp),
                kernel.probe_strip_activity::<false>(cp, pp),
            )
        };
        assert_eq!(
            act_k0, act_s0,
            "[{tier_name}] probe_strip_activity<false> {tag} off={off}"
        );

        // SAFETY: `cp` and `pp` each point to 16 initialized `Vec4u8` pixels (`off + 64 <= 128`).
        let (act_s1, act_k1) = unsafe {
            (
                ScalarKernel.probe_strip_activity::<true>(cp, pp),
                kernel.probe_strip_activity::<true>(cp, pp),
            )
        };
        assert_eq!(
            act_k1, act_s1,
            "[{tier_name}] probe_strip_activity<true> {tag} off={off}"
        );

        // SAFETY: `cp` and `pp` each point to 16 initialized `Vec4u8` pixels (`off + 64 <= 128`).
        let (ch_s0, ch_k0) = unsafe {
            (
                ScalarKernel.probe_curr_strip_hash::<false>(cp, pp),
                kernel.probe_curr_strip_hash::<false>(cp, pp),
            )
        };
        assert_eq!(
            ch_k0, ch_s0,
            "[{tier_name}] probe_curr_strip_hash<false> {tag} off={off}"
        );

        // SAFETY: `cp` and `pp` each point to 16 initialized `Vec4u8` pixels (`off + 64 <= 128`).
        let (ch_s1, ch_k1) = unsafe {
            (
                ScalarKernel.probe_curr_strip_hash::<true>(cp, pp),
                kernel.probe_curr_strip_hash::<true>(cp, pp),
            )
        };
        assert_eq!(
            ch_k1, ch_s1,
            "[{tier_name}] probe_curr_strip_hash<true> {tag} off={off}"
        );

        // SAFETY: `cp` points to 16 initialized `Vec4u8` pixels (`off + 64 <= 128`).
        let (ph_s0, ph_k0) = unsafe {
            (
                ScalarKernel.hash_prev_strip_non_uniform::<false>(cp),
                kernel.hash_prev_strip_non_uniform::<false>(cp),
            )
        };
        assert_eq!(
            ph_k0, ph_s0,
            "[{tier_name}] hash_prev_strip_non_uniform<false> {tag} off={off}"
        );
        if ch_k0.0 {
            assert_eq!(
                ph_k0, ch_k0.1,
                "[{tier_name}] curr vs prev hash<false> mismatch {tag} off={off}"
            );
        } else {
            assert_eq!(
                ch_k0.1, None,
                "[{tier_name}] unchanged curr hash<false> must be None {tag} off={off}"
            );
        }

        // SAFETY: `cp` points to 16 initialized `Vec4u8` pixels (`off + 64 <= 128`).
        let (ph_s1, ph_k1) = unsafe {
            (
                ScalarKernel.hash_prev_strip_non_uniform::<true>(cp),
                kernel.hash_prev_strip_non_uniform::<true>(cp),
            )
        };
        assert_eq!(
            ph_k1, ph_s1,
            "[{tier_name}] hash_prev_strip_non_uniform<true> {tag} off={off}"
        );
        if ch_k1.0 {
            assert_eq!(
                ph_k1, ch_k1.1,
                "[{tier_name}] curr vs prev hash<true> mismatch {tag} off={off}"
            );
        } else {
            assert_eq!(
                ch_k1.1, None,
                "[{tier_name}] unchanged curr hash<true> must be None {tag} off={off}"
            );
        }
    };

    let probe_offs: &[usize] = if cfg!(miri) {
        &[0, 1, 60]
    } else {
        &[0, 1, 3, 4, 7, 12, 16, 28, 32, 60]
    };
    for &off in probe_offs {
        check_probes(&textured, &textured, off, "identical_textured");
        check_probes(&solid, &solid, off, "identical_solid");
        check_probes(&solid, &textured, off, "solid_vs_textured");
        check_probes(&textured, &solid, off, "textured_vs_solid");
    }
    // Per-lane alpha-only, single-pixel RGB diff, and single-pixel non-uniformity.
    let probe_lanes: &[usize] = if cfg!(miri) {
        &[0, 7, 15]
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    };
    for &lane in probe_lanes {
        let mut alpha_only = textured;
        alpha_only[lane].3 ^= 0x55;
        check_probes(&alpha_only, &textured, lane * 4, "alpha_only_textured");

        let mut solid_alpha_diff = solid;
        solid_alpha_diff[lane].3 ^= 0x33;
        check_probes(&solid_alpha_diff, &solid, 4, "alpha_only_solid");

        let mut rgb_diff = textured;
        rgb_diff[lane].1 ^= 0x01;
        check_probes(&rgb_diff, &textured, 8, "single_px_rgb_diff");

        let mut almost_solid = solid;
        almost_solid[lane].2 ^= 0x10;
        check_probes(&almost_solid, &solid, 12, "almost_solid_non_uniform");
    }

    // `score_strip_row`: sweep matching counts `ok = 0..=16` (including the
    // exact `11` vs `12` boundary), `moved = 0` vs `moved = 1` at each lane,
    // and alpha-only diffs under `HAS_ALPHA = false / true`.
    let ok_counts: &[usize] = if cfg!(miri) {
        &[0, 11, 12, 16]
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    };
    let move_lanes: &[usize] = if cfg!(miri) {
        &[0, 15]
    } else {
        &[0, 1, 7, 8, 11, 12, 15]
    };
    for &ok in ok_counts {
        let mut curr = textured;
        for px in curr.iter_mut().skip(ok) {
            px.0 ^= 0xFF;
        }
        let prev_src = textured;
        let prev_dst_static = curr;
        curr_raw[4..68].copy_from_slice(bytemuck::bytes_of(&curr));
        prev_raw[8..72].copy_from_slice(bytemuck::bytes_of(&prev_src));
        prev_dst_raw[12..76].copy_from_slice(bytemuck::bytes_of(&prev_dst_static));
        let cp = curr_raw.as_ptr().wrapping_add(4).cast::<Vec4u8>();
        let psp = prev_raw.as_ptr().wrapping_add(8).cast::<Vec4u8>();
        let pdp = prev_dst_raw.as_ptr().wrapping_add(12).cast::<Vec4u8>();
        // SAFETY: `cp`, `psp`, and `pdp` each point to 16 initialized `Vec4u8` pixels.
        let (s0, k0, s1, k1) = unsafe {
            (
                ScalarKernel.score_strip_row::<false>(cp, psp, pdp),
                kernel.score_strip_row::<false>(cp, psp, pdp),
                ScalarKernel.score_strip_row::<true>(cp, psp, pdp),
                kernel.score_strip_row::<true>(cp, psp, pdp),
            )
        };
        assert_eq!(
            k0, s0,
            "[{tier_name}] score_strip_row<false> static ok={ok}"
        );
        assert_eq!(k1, s1, "[{tier_name}] score_strip_row<true> static ok={ok}");

        for &move_lane in move_lanes {
            let mut pd_rgb = curr;
            pd_rgb[move_lane].2 ^= 0x7F;
            prev_dst_raw[12..76].copy_from_slice(bytemuck::bytes_of(&pd_rgb));
            // SAFETY: `cp`, `psp`, and `pdp` each point to 16 initialized `Vec4u8` pixels.
            let (s0, k0, s1, k1) = unsafe {
                (
                    ScalarKernel.score_strip_row::<false>(cp, psp, pdp),
                    kernel.score_strip_row::<false>(cp, psp, pdp),
                    ScalarKernel.score_strip_row::<true>(cp, psp, pdp),
                    kernel.score_strip_row::<true>(cp, psp, pdp),
                )
            };
            assert_eq!(
                k0, s0,
                "[{tier_name}] score_strip_row<false> moved ok={ok} lane={move_lane}"
            );
            assert_eq!(
                k1, s1,
                "[{tier_name}] score_strip_row<true> moved ok={ok} lane={move_lane}"
            );

            let mut pd_alpha = curr;
            pd_alpha[move_lane].3 ^= 0x44;
            prev_dst_raw[12..76].copy_from_slice(bytemuck::bytes_of(&pd_alpha));
            // SAFETY: `cp`, `psp`, and `pdp` each point to 16 initialized `Vec4u8` pixels.
            let (s0, k0, s1, k1) = unsafe {
                (
                    ScalarKernel.score_strip_row::<false>(cp, psp, pdp),
                    kernel.score_strip_row::<false>(cp, psp, pdp),
                    ScalarKernel.score_strip_row::<true>(cp, psp, pdp),
                    kernel.score_strip_row::<true>(cp, psp, pdp),
                )
            };
            assert_eq!(
                k0, s0,
                "[{tier_name}] score_strip_row<false> alpha_move ok={ok} lane={move_lane}"
            );
            assert_eq!(
                k1, s1,
                "[{tier_name}] score_strip_row<true> alpha_move ok={ok} lane={move_lane}"
            );
        }
    }

    // 2. `copy_bytes_stream` across lengths `0..=65, 127, 128, 129, 255, 256, 300`
    //    and all 64B-relative destination alignments with genuinely uninitialized
    //    destinations and sentinel guard bytes.
    let mut src_buf = vec![0u8; 512];
    for (i, b) in src_buf.iter_mut().enumerate() {
        *b = ((i * 53 + 17) & 0xFF) as u8;
    }
    let mut dst_buf = GuardedUninitBuf::new();
    let lengths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 16, 33, 64, 65, 128, 300]
    } else {
        (0..=65).chain([127, 128, 129, 255, 256, 300]).collect()
    };
    let align_offsets: &[usize] = if cfg!(miri) {
        &[0, 1, 33, 63]
    } else {
        &[0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63]
    };
    for &dst_misalign in align_offsets {
        let src_off = (dst_misalign * 7) % 61;
        for &len in &lengths {
            let dst_uninit = dst_buf.prepare_bytes(len, dst_misalign);
            // SAFETY: `src_off + len <= 512`, `dst_uninit` is writable for `len`
            // bytes, and `src_buf` and `dst_buf` are disjoint allocations.
            unsafe {
                kernel.copy_bytes_stream(
                    src_buf.as_ptr().add(src_off),
                    dst_uninit.as_mut_ptr().cast(),
                    len,
                );
            }
            kernel.fence_stream();
            let ctx = format!("[{tier_name}] copy_bytes_stream len={len} misalign={dst_misalign}");
            // SAFETY: `copy_bytes_stream` initialized all `len` destination bytes above.
            let got = unsafe { dst_buf.assume_init_bytes_and_check_guards(&ctx) };
            assert_eq!(got, &src_buf[src_off..src_off + len], "{ctx}");
        }
    }
}

#[inline(always)]
fn verify_palette_kernel_matches_scalar<K: RowKernel>(kernel: K, tier_name: &str) {
    let widths: Vec<usize> = if cfg!(miri) {
        vec![1, 16, 17, 64, 65]
    } else {
        (1..=65).chain([127, 128, 129, 255, 256, 300]).collect()
    };

    // 1. `validate_palette_indices` across boundary counts and OOB positions.
    let val_colors: &[usize] = if cfg!(miri) {
        &[2, 3, 5, 17, 256]
    } else {
        &[2, 3, 4, 5, 15, 16, 17, 128, 255, 256]
    };
    let val_lens: &[usize] = if cfg!(miri) {
        &[0, 1, 16, 64, 129]
    } else {
        &[0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 131]
    };
    for &n_colors in val_colors {
        for &len in val_lens {
            let valid_byte: u8 = if n_colors <= 2 {
                0xAA
            } else if n_colors == 3 {
                0b10_01_00_10
            } else if n_colors <= 4 {
                0xFF
            } else if n_colors <= 16 {
                let hi = (n_colors - 1) as u8;
                let lo = ((n_colors - 2) as u8) & 0x0F;
                (hi << 4) | lo
            } else {
                (n_colors - 1) as u8
            };
            let mut buf = vec![valid_byte; len];
            assert!(
                kernel.validate_palette_indices(n_colors, &buf),
                "[{tier_name}] validate valid n_colors={n_colors} len={len}"
            );
            if len > 0
                && (n_colors == 3 || (5..16).contains(&n_colors) || (17..256).contains(&n_colors))
            {
                let positions: Vec<usize> = if cfg!(miri) {
                    vec![0, len - 1]
                } else {
                    vec![0, len / 2, len - 1]
                };
                for pos in positions {
                    let bad_vals: &[u8] = if n_colors == 3 {
                        if cfg!(miri) {
                            &[0b00_00_00_11, 0b11_00_00_00]
                        } else {
                            &[0b00_00_00_11, 0b00_00_11_00, 0b00_11_00_00, 0b11_00_00_00]
                        }
                    } else if n_colors < 16 {
                        if cfg!(miri) {
                            &[n_colors as u8, 0xF0]
                        } else {
                            &[n_colors as u8, (n_colors as u8) << 4, 0x0F, 0xF0]
                        }
                    } else {
                        &[n_colors as u8, 255]
                    };
                    for &bad in bad_vals {
                        buf[pos] = bad;
                        assert_eq!(
                            kernel.validate_palette_indices(n_colors, &buf),
                            ScalarKernel.validate_palette_indices(n_colors, &buf),
                            "[{tier_name}] validate bad n_colors={n_colors} len={len} pos={pos} bad={bad:#x}"
                        );
                        assert!(
                            !kernel.validate_palette_indices(n_colors, &buf),
                            "[{tier_name}] missed OOB n_colors={n_colors} len={len} pos={pos} bad={bad:#x}"
                        );
                        buf[pos] = valid_byte;
                    }
                }
            }
        }
    }

    // 2. `pack_palette_indices` and `decode_palette_{1,2,4,8}bpp_row` across
    //    widths, color counts, `idx_pos` offsets, `STREAM = true/false`, and
    //    aligned/unaligned destinations.
    let mut pal256_bytes = Vec::with_capacity(256 * 4);
    let mut lut8 = [0u32; palette::MAX_PALETTE_COLORS];
    for (i, slot) in lut8.iter_mut().enumerate() {
        let px = [
            (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8,
            (i.wrapping_mul(73).wrapping_add(29) & 0xFF) as u8,
            (i.wrapping_mul(113).wrapping_add(53) & 0xFF) as u8,
            if i % 3 == 0 {
                0xFF
            } else {
                (0x40 + (i & 0x7F)) as u8
            },
        ];
        pal256_bytes.extend_from_slice(&px);
        *slot = u32::from_ne_bytes(px);
    }
    let c0 = Vec4u8(
        pal256_bytes[0],
        pal256_bytes[1],
        pal256_bytes[2],
        pal256_bytes[3],
    );
    let c1 = Vec4u8(
        pal256_bytes[4],
        pal256_bytes[5],
        pal256_bytes[6],
        pal256_bytes[7],
    );
    let lut2: [Vec4u8; 4] = std::array::from_fn(|i| {
        Vec4u8(
            pal256_bytes[i * 4],
            pal256_bytes[i * 4 + 1],
            pal256_bytes[i * 4 + 2],
            pal256_bytes[i * 4 + 3],
        )
    });
    let lut4 = palette::PaletteLut4::from_bytes(true, &pal256_bytes[..16 * 4], 16);

    let pack_colors: &[usize] = if cfg!(miri) {
        &[2, 3, 5, 17]
    } else {
        &[2, 3, 4, 5, 15, 16, 17, 128, 255, 256]
    };
    for &tw in &widths {
        let max_off = 15usize;
        let total_px = tw + max_off;
        for &n_colors in pack_colors {
            let indices: Vec<u8> = (0..total_px)
                .map(|i| ((i.wrapping_mul(19).wrapping_add(tw * 7 + n_colors)) % n_colors) as u8)
                .collect();
            let exp_len = crate::format::packed_palette_indices_len(total_px, n_colors);
            let mut packed_s = vec![0xA5u8; exp_len];
            let mut packed_k = vec![0x5Au8; exp_len];
            let len_s = ScalarKernel.pack_palette_indices(&indices, n_colors, &mut packed_s);
            let len_k = kernel.pack_palette_indices(&indices, n_colors, &mut packed_k);
            assert_eq!(len_k, exp_len);
            assert_eq!(len_k, len_s);
            assert_eq!(
                packed_k, packed_s,
                "[{tier_name}] pack_palette_indices n_colors={n_colors} total_px={total_px}"
            );
            assert!(
                kernel.validate_palette_indices(n_colors, &packed_k),
                "[{tier_name}] validate packed n_colors={n_colors} total_px={total_px}"
            );

            // Decode with both aligned (`idx_pos = 0`) and unaligned (`idx_pos = 1..=7`)
            // offsets, and both aligned+streaming (`STREAM = true` when `tw % 16 == 0`)
            // and unaligned (`STREAM = false`) output buffers.
            let mut dst_buf = GuardedUninitBuf::new();
            let mut exp_row = vec![MaybeUninit::uninit(); tw];

            let idx_offsets: &[usize] = if cfg!(miri) {
                &[0, 7]
            } else if tw.is_multiple_of(16) {
                &[0, 1, 2, 3, 5, 7, 8]
            } else {
                &[0, 1, 3, 7]
            };
            for &idx_pos in idx_offsets {
                // SAFETY: `packed_k` holds `total_px >= idx_pos + tw` valid indices.
                unsafe {
                    if n_colors <= 2 {
                        ScalarKernel.decode_palette_1bpp_row::<false>(
                            c0,
                            c1,
                            &packed_k,
                            idx_pos,
                            &mut exp_row,
                        );
                    } else if n_colors <= 4 {
                        ScalarKernel.decode_palette_2bpp_row::<false>(
                            &lut2,
                            &packed_k,
                            idx_pos,
                            &mut exp_row,
                        );
                    } else if n_colors <= 16 {
                        ScalarKernel.decode_palette_4bpp_row::<false>(
                            &lut4,
                            &packed_k,
                            idx_pos,
                            &mut exp_row,
                        );
                    } else {
                        ScalarKernel.decode_palette_8bpp_row::<false>(
                            &lut8,
                            &packed_k[idx_pos..idx_pos + tw],
                            &mut exp_row,
                        );
                    }
                }
                let exp_init: Vec<Vec4u8> = exp_row
                    .iter()
                    // SAFETY: Scalar decode initialized all `tw` pixels in `exp_row`.
                    .map(|m| unsafe { m.assume_init() })
                    .collect();

                let can_stream =
                    K::STREAM_ALIGN > 1 && tw.is_multiple_of(16) && idx_pos.is_multiple_of(8);
                let modes: &[(bool, usize)] = if can_stream {
                    &[(true, 0usize), (false, 4usize)]
                } else if cfg!(miri) {
                    &[(false, 4usize)]
                } else {
                    &[(false, 0usize), (false, 4usize)]
                };
                for &(stream, misalign) in modes {
                    let dst_uninit = dst_buf.prepare_pixels(tw, misalign);
                    // SAFETY: `packed_k` holds `total_px >= idx_pos + tw` valid indices,
                    // and when `stream` is `true`, `misalign == 0` guarantees 64-byte
                    // alignment, `tw % 16 == 0`, and `idx_pos % 8 == 0`.
                    unsafe {
                        if n_colors <= 2 {
                            if stream {
                                kernel.decode_palette_1bpp_row::<true>(
                                    c0, c1, &packed_k, idx_pos, dst_uninit,
                                );
                            } else {
                                kernel.decode_palette_1bpp_row::<false>(
                                    c0, c1, &packed_k, idx_pos, dst_uninit,
                                );
                            }
                        } else if n_colors <= 4 {
                            if stream {
                                kernel.decode_palette_2bpp_row::<true>(
                                    &lut2, &packed_k, idx_pos, dst_uninit,
                                );
                            } else {
                                kernel.decode_palette_2bpp_row::<false>(
                                    &lut2, &packed_k, idx_pos, dst_uninit,
                                );
                            }
                        } else if n_colors <= 16 {
                            if stream {
                                kernel.decode_palette_4bpp_row::<true>(
                                    &lut4, &packed_k, idx_pos, dst_uninit,
                                );
                            } else {
                                kernel.decode_palette_4bpp_row::<false>(
                                    &lut4, &packed_k, idx_pos, dst_uninit,
                                );
                            }
                        } else if stream {
                            kernel.decode_palette_8bpp_row::<true>(
                                &lut8,
                                &packed_k[idx_pos..idx_pos + tw],
                                dst_uninit,
                            );
                        } else {
                            kernel.decode_palette_8bpp_row::<false>(
                                &lut8,
                                &packed_k[idx_pos..idx_pos + tw],
                                dst_uninit,
                            );
                        }
                    }
                    if stream {
                        kernel.fence_stream();
                    }
                    let ctx = format!(
                        "[{tier_name}] decode_palette n_colors={n_colors} tw={tw} idx_pos={idx_pos} stream={stream}"
                    );
                    // SAFETY: `decode_palette_*bpp_row` initialized all `tw` pixels above.
                    let dst = unsafe { dst_buf.assume_init_pixels_and_check_guards(&ctx) };
                    assert_eq!(dst, &exp_init[..], "{ctx}");
                }
            }
        }
    }

    // 3. Whole-tile `decode_palette_tile` across odd/SIMD widths & heights,
    //    packed/padded strides, `allow_stream = false/true` (aligned & unaligned),
    //    `pal_has_alpha = false/true`, and upfront OOB rejection leaving zero
    //    partial destination writes.
    verify_palette_tile_decode(kernel, tier_name);
}

#[inline(always)]
fn verify_palette_tile_decode<K: RowKernel>(kernel: K, tier_name: &str) {
    use palette::decode_palette_tile;
    use palette::parse_palette_header;
    use view::ImagePointer;
    use view::TileViewMut;

    let color_counts: &[usize] = if cfg!(miri) {
        &[2, 3, 5, 17]
    } else {
        &[2, 3, 4, 5, 15, 16, 17, 128, 255, 256]
    };
    let widths: &[usize] = if cfg!(miri) {
        &[1, 16]
    } else {
        &[
            1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 256,
        ]
    };
    let heights: &[usize] = if cfg!(miri) {
        &[2]
    } else {
        &[1, 3, 5, 17, 128]
    };

    let tier = arch::Tier::detect();
    let mut scratch = palette::PaletteScratch::new();
    let max_stride = if cfg!(miri) { 32 } else { 256 + 32 };
    let max_h = if cfg!(miri) { 4 } else { 130 };
    let mut src_buf = vec![Vec4u8(0, 0, 0, 0xFF); max_stride * max_h];
    let mut aligned_bytes = AlignedBuf64::with_len_filled(max_stride * max_h * 4, 0xCC);

    for &tw in widths {
        for &th in heights {
            if !cfg!(miri) && th == 128 && !matches!(tw, 16 | 33 | 64 | 128 | 256) {
                continue;
            }
            let n_px = tw * th;
            for &n_colors in color_counts {
                for pal_has_alpha in [false, true] {
                    let layouts: &[(usize, usize, usize, bool)] = if cfg!(miri) {
                        &[(tw, 0, 0, true), (tw + 7, 2, 1, false)]
                    } else {
                        &[
                            (tw, 0, 0, true),
                            (tw.div_ceil(16) * 16 + 16, 0, 1, true),
                            (tw + 13, 1, 1, true),
                            (tw + 7, 2, 0, false),
                        ]
                    };
                    for &(stride_px, x0, y0, allow_stream) in layouts {
                        if !cfg!(miri) && th > 5 && x0 != 0 {
                            continue;
                        }
                        let actual_colors = n_colors.min(n_px);
                        if actual_colors < 2 {
                            continue;
                        }
                        for ry in 0..th {
                            for rx in 0..tw {
                                let i = ry * tw + rx;
                                let c = if i < actual_colors {
                                    i
                                } else {
                                    (i.wrapping_mul(37) ^ (ry * 13)) % actual_colors
                                };
                                let a = if pal_has_alpha {
                                    0x40 + ((c * 19) & 0xBF) as u8
                                } else {
                                    0xFF
                                };
                                src_buf[(y0 + ry) * stride_px + x0 + rx] = Vec4u8(
                                    (c.wrapping_mul(17) & 0xFF) as u8,
                                    (c.wrapping_mul(53).wrapping_add(7) & 0xFF) as u8,
                                    (c.wrapping_mul(97).wrapping_add(29) & 0xFF) as u8,
                                    a,
                                );
                            }
                        }
                        let src_ptr = src_buf.as_ptr();
                        // SAFETY: `src_buf` outlives `bp` for this iteration.
                        let bp = unsafe { BufferPointer::new(&src_ptr, src_buf.len()) };
                        let img = ImagePointer::new(bp, stride_px, y0 + th + 1, stride_px);
                        let rect = TileRect {
                            x: x0 as u32,
                            y: y0 as u32,
                            w: tw as u32,
                            h: th as u32,
                        };
                        let got_n = if pal_has_alpha {
                            scratch.try_encode_2d::<true>(img, rect)
                        } else {
                            scratch.try_encode_2d::<false>(img, rect)
                        }
                        .unwrap();
                        assert_eq!(got_n, actual_colors);
                        scratch.pack_indices_range(tier, 0, n_px, got_n);
                        let packed = scratch.packed_indices(0, n_px, got_n);
                        let mut pal_bytes = Vec::with_capacity(got_n * 4);
                        for &c in &scratch.palette[..got_n] {
                            let b = c.to_le_bytes();
                            pal_bytes.extend_from_slice(if pal_has_alpha {
                                &b[..]
                            } else {
                                &b[..3]
                            });
                        }
                        let (parsed_n, exp_len) =
                            parse_palette_header(pal_has_alpha, &pal_bytes, n_px).unwrap();
                        assert_eq!(parsed_n, got_n);
                        assert_eq!(exp_len, packed.len());

                        let sentinel = Vec4u8(0xDE, 0xAD, 0xBE, 0xEF);
                        let dst_total = stride_px * (y0 + th + 1);
                        // SAFETY: `aligned_bytes` is 64-byte aligned and holds >= `dst_total * 4` bytes.
                        let dst_px = unsafe {
                            std::slice::from_raw_parts_mut(
                                aligned_bytes.as_mut_ptr().cast::<MaybeUninit<Vec4u8>>(),
                                dst_total,
                            )
                        };
                        dst_px.fill(MaybeUninit::new(sentinel));
                        // Leave the destination tile interior genuinely uninitialized so Miri
                        // catches any uninitialized read inside palette tile decode.
                        for ry in y0..(y0 + th) {
                            let row_start = ry * stride_px + x0;
                            dst_px[row_start..row_start + tw].fill(MaybeUninit::uninit());
                        }
                        let dst_base_addr = dst_px.as_ptr() as usize + (y0 * stride_px + x0) * 4;
                        let mut full_view =
                            TileViewMut::from_slice(dst_px, stride_px, y0 + th + 1, stride_px);
                        let tile_view = full_view.sub_tile_mut(x0, y0, tw, th);
                        let streamed = decode_palette_tile(
                            kernel,
                            pal_has_alpha,
                            &pal_bytes,
                            parsed_n,
                            packed,
                            tile_view,
                            allow_stream,
                        )
                        .unwrap();
                        if streamed {
                            kernel.fence_stream();
                        }
                        let expect_stream = allow_stream
                            && K::STREAM_ALIGN > 1
                            && tw.is_multiple_of(16)
                            && dst_base_addr.is_multiple_of(K::STREAM_ALIGN)
                            && (stride_px * 4).is_multiple_of(K::STREAM_ALIGN);
                        assert_eq!(
                            streamed, expect_stream,
                            "[{tier_name}] streamed mismatch tw={tw} th={th} n={actual_colors} x0={x0} stride={stride_px}"
                        );
                        for ry in 0..(y0 + th + 1) {
                            for rx in 0..stride_px {
                                // SAFETY: Every element of `dst_px` was initialized to `sentinel`
                                // or overwritten by `decode_palette_tile`.
                                let got = unsafe { dst_px[ry * stride_px + rx].assume_init() };
                                let in_tile = ry >= y0 && ry < y0 + th && rx >= x0 && rx < x0 + tw;
                                let exp = if in_tile {
                                    src_buf[ry * stride_px + rx]
                                } else {
                                    sentinel
                                };
                                assert_eq!(
                                    got, exp,
                                    "[{tier_name}] pixel mismatch at ({rx},{ry}) tw={tw} th={th} n={actual_colors} alpha={pal_has_alpha} stream={allow_stream}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // Upfront OOB rejection across 2/4/8-bpp must leave canvas completely untouched.
    let sentinel = Vec4u8(0xAA, 0x55, 0xCC, 0x33);
    let mut canvas = vec![MaybeUninit::new(sentinel); 64 * 4];
    let check_untouched = |canvas: &[MaybeUninit<Vec4u8>]| {
        for slot in canvas {
            // SAFETY: Every element was initialized to `sentinel`.
            assert_eq!(unsafe { slot.assume_init() }, sentinel);
        }
    };

    let pal3 = vec![1u8; 3 * 3];
    let bad3_pos: &[usize] = if cfg!(miri) { &[0, 63] } else { &[0, 31, 63] };
    for &bad_byte in bad3_pos {
        let mut bad = vec![0b10_01_00_10u8; 64];
        bad[bad_byte] |= 0b1100_0000;
        let dst = TileViewMut::from_contiguous_slice(&mut canvas, 64, 4);
        assert!(
            decode_palette_tile(kernel, false, &pal3, 3, &bad, dst, true).is_err(),
            "[{tier_name}] expected 2-bpp OOB error at byte {bad_byte}"
        );
        check_untouched(&canvas);
    }

    let pal15 = vec![2u8; 15 * 3];
    let bad15_pos: &[usize] = if cfg!(miri) {
        &[0, 127]
    } else {
        &[0, 31, 63, 127]
    };
    for &bad_byte in bad15_pos {
        for bad_val in [0x0Fu8, 0xF0u8] {
            let mut bad = vec![0xE3u8; 128];
            bad[bad_byte] = bad_val;
            let dst = TileViewMut::from_contiguous_slice(&mut canvas, 64, 4);
            assert!(
                decode_palette_tile(kernel, false, &pal15, 15, &bad, dst, true).is_err(),
                "[{tier_name}] expected 4-bpp OOB error at byte {bad_byte} val={bad_val:#x}"
            );
            check_untouched(&canvas);
        }
    }

    let pal255 = vec![3u8; 255 * 3];
    let bad255_pos: &[usize] = if cfg!(miri) {
        &[0, 255]
    } else {
        &[0, 31, 63, 127, 255]
    };
    for &bad_byte in bad255_pos {
        let mut bad = vec![254u8; 256];
        bad[bad_byte] = 255;
        let dst = TileViewMut::from_contiguous_slice(&mut canvas, 64, 4);
        assert!(
            decode_palette_tile(kernel, false, &pal255, 255, &bad, dst, true).is_err(),
            "[{tier_name}] expected 8-bpp OOB error at byte {bad_byte}"
        );
        check_untouched(&canvas);
    }
}

/// Compares every compiled, host-supported SIMD kernel bit-for-bit against
/// [`ScalarKernel`] across all edge widths for every row primitive.
#[test]
fn test_arch_kernel_matches_scalar_reference() {
    let tested = arch::verify_all_supported_kernels();
    assert_eq!(tested, arch::Tier::supported_tiers());
    assert!(!tested.is_empty());

    // Confirm that compiling with SIMD target features genuinely exercises the
    // matching SIMD tier (including under Miri) instead of falling through to
    // scalar.
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        ))]
        assert_eq!(
            tested.iter().map(|t| t.label()).collect::<Vec<_>>(),
            ["avx512"]
        );
        #[cfg(all(
            target_feature = "avx2",
            not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )),
        ))]
        assert!(tested.iter().any(|t| t.label() == "avx2"));
        #[cfg(all(
            target_feature = "ssse3",
            not(target_feature = "avx2"),
            not(all(
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512vbmi",
            )),
        ))]
        assert!(tested.iter().any(|t| t.label() == "ssse3"));
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
    ))]
    assert_eq!(tested[0].label(), "neon");
}

#[test]
fn test_arch_diff_and_scan_kernel_matches_scalar() {
    struct VerifyDiffAndScan(&'static str);

    impl arch::WithRowKernel for VerifyDiffAndScan {
        type Output = ();

        #[inline(always)]
        fn call<K: RowKernel>(self, kernel: K) {
            verify_diff_and_scan_kernel_matches_scalar(kernel, self.0);
        }
    }

    for tier in arch::Tier::supported_tiers() {
        tier.dispatch(VerifyDiffAndScan(tier.label()));
    }
}

#[test]
fn test_arch_palette_kernel_matches_scalar() {
    struct VerifyPalette(&'static str);

    impl arch::WithRowKernel for VerifyPalette {
        type Output = ();

        #[inline(always)]
        fn call<K: RowKernel>(self, kernel: K) {
            verify_palette_kernel_matches_scalar(kernel, self.0);
        }
    }

    for tier in arch::Tier::supported_tiers() {
        tier.dispatch(VerifyPalette(tier.label()));
    }
}

#[test]
fn test_arch_scroll_kernel_matches_scalar() {
    struct VerifyScroll(&'static str);

    impl arch::WithRowKernel for VerifyScroll {
        type Output = ();

        #[inline(always)]
        fn call<K: RowKernel>(self, kernel: K) {
            verify_scroll_kernel_matches_scalar(kernel, self.0);
        }
    }

    for tier in arch::Tier::supported_tiers() {
        tier.dispatch(VerifyScroll(tier.label()));
    }
}

#[test]
fn test_arch_heuristics_kernel_matches_scalar() {
    struct VerifyHeuristics(&'static str);

    impl arch::WithRowKernel for VerifyHeuristics {
        type Output = ();

        #[inline(always)]
        fn call<K: RowKernel>(self, kernel: K) {
            verify_bimodal_kernel_matches_scalar(kernel, self.0);
            verify_chroma_bleed_kernel_matches_scalar(kernel, self.0);
        }
    }

    for tier in arch::Tier::supported_tiers() {
        tier.dispatch(VerifyHeuristics(tier.label()));
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_x86_tier_detection_and_pruning() {
    let supported = arch::X86Tier::supported_tiers();
    assert!(!supported.is_empty());

    let mut expected_labels = Vec::new();
    #[cfg(all(
        not(target_feature = "ssse3"),
        not(target_feature = "avx2"),
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )),
    ))]
    expected_labels.push("scalar");

    #[cfg(all(
        not(target_feature = "avx2"),
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )),
    ))]
    if std::arch::is_x86_feature_detected!("ssse3") {
        expected_labels.push("ssse3");
    }

    #[cfg(not(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    )))]
    if std::arch::is_x86_feature_detected!("avx2") {
        expected_labels.push("avx2");
    }

    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
    {
        expected_labels.push("avx512");
    }

    let got_labels: Vec<&str> = supported.iter().map(|t| t.label()).collect();
    assert_eq!(got_labels, expected_labels);

    let detected = arch::X86Tier::detect();
    assert_eq!(detected, *supported.last().unwrap());
    // Second call exercises the relaxed-atomic cache fast path.
    assert_eq!(arch::X86Tier::detect(), detected);

    #[cfg(all(
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    ))]
    assert_eq!(std::mem::size_of::<arch::X86Tier>(), 0);
}

#[cfg(all(feature = "encode", feature = "decode"))]
fn filter_and_compress_with_tier(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    compressor: &mut ShardingCompressor,
) -> CompressedTiles {
    let mut streaming_opt = None;
    filter_and_compress_full_streaming_with_tier(
        tier,
        data,
        0,
        0,
        metadata,
        mode,
        None,
        None,
        compressor,
        |streaming| {
            streaming_opt = Some(streaming);
        },
    );
    let streaming = streaming_opt.unwrap();
    let tile_rects = streaming.header.tile_rects;
    let mut tiles: Vec<CompressedTile> = streaming.tiles.into_iter().collect();
    tiles.sort_by_key(|t| t.tile_idx);
    CompressedTiles {
        metadata,
        tile_rects,
        tiles,
    }
}

#[cfg(all(feature = "encode", feature = "decode"))]
fn decompress_and_unfilter_with_tier(
    tier: arch::Tier,
    tiles: &CompressedTiles,
    decompressor: &mut ShardingDecompressor,
    output_buf: &mut [u8],
) -> Result<()> {
    let validated =
        crate::format::ValidatedHeader::from_tile_layout(tiles.metadata, &tiles.tile_rects)
            .location(loc!())?;
    let n_tiles = tiles.tiles.len();
    let next_idx = AtomicUsize::new(0);
    unfilter_tiles_parallel_with_tier(
        tier,
        decompressor,
        validated,
        tiles.metadata.stride as usize,
        crate::filtering::decode::TileDecodeMode::Full {
            output_buf,
            tile_cache: None,
        },
        || {
            let i = next_idx.fetch_add(1, Ordering::Relaxed);
            (i < n_tiles).then(|| Ok(Cow::Borrowed(&tiles.tiles[i])))
        },
    )
}

/// Exercises cross-tier encode -> decode interoperability (every compiled,
/// host-supported `(enc_tier, dec_tier)` pair) across lossless AoS/palette/solid
/// and hybrid translucent JPEG tiles, plus shadow-diff incremental parity.
#[cfg(all(feature = "encode", feature = "decode"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_cross_tier_encode_decode_and_shadow_diff_parity() {
    let tiers = arch::Tier::supported_tiers();
    assert!(!tiers.is_empty());

    with_test_codec(|compressor, decompressor| {
        let tr = |x, y, w, h| TileRect { x, y, w, h };

        // 1. Multi-tile `300x280` frame exercising 256x256 + clipped right/bottom
        //    edge tiles, all 4 row predictors, solid, palette, and varying alpha.
        let (w, h) = (300i32, 280i32);
        let mut lossless_frame = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = (y * w as usize + x) * 4;
                let (b, g, r) = match (y / 32) % 4 {
                    0 => (
                        ((x * 131 + y * 59) & 0xFF) as u8,
                        ((x * 97 + y * 173) & 0xFF) as u8,
                        ((x * 61 + y * 211) & 0xFF) as u8,
                    ),
                    1 => ((x * 2) as u8, (x * 2 + 10) as u8, (x * 2 + 20) as u8),
                    2 => (
                        ((x * 37) & 0xFF) as u8,
                        ((x * 53) & 0xFF) as u8,
                        ((x * 71) & 0xFF) as u8,
                    ),
                    _ => ((x + y * 2) as u8, (x * 2 + y * 3) as u8, (x * 3 + y) as u8),
                };
                lossless_frame[off] = b;
                lossless_frame[off + 1] = g;
                lossless_frame[off + 2] = r;
                lossless_frame[off + 3] = ((x * 5 + y * 11) & 0xFF) as u8;
            }
        }

        for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
            let meta = BufferMetadata {
                width: w,
                height: h,
                stride: w * 4,
                format,
            };
            let mut expected = lossless_frame.clone();
            if format == BufferFormat::Xrgb8888 {
                for px in expected.as_chunks_mut::<4>().0 {
                    px[3] = 0xFF;
                }
            }
            let ptr = lossless_frame.as_ptr();
            // SAFETY: `lossless_frame` outlives `bp`.
            let bp = unsafe { BufferPointer::new(&ptr, lossless_frame.len()) };

            let mut encoded_by_tier = Vec::with_capacity(tiers.len());
            for &enc_tier in &tiers {
                let tiles = filter_and_compress_with_tier(
                    enc_tier,
                    bp,
                    meta,
                    CompressionMode::Lossless,
                    compressor,
                );
                encoded_by_tier.push((enc_tier, tiles));
            }

            // Every lossless tier must emit byte-identical wire payloads.
            for (enc_tier, tiles) in &encoded_by_tier[1..] {
                assert_eq!(
                    tiles, &encoded_by_tier[0].1,
                    "lossless tile mismatch between {:?} and {enc_tier:?} ({format:?})",
                    encoded_by_tier[0].0
                );
            }

            // Every `(enc_tier, dec_tier)` pair must decode bit-exact at both alignments.
            let mut buf = vec![0xAAu8; expected.len() + 68];
            let aligned_off = (64 - (buf.as_ptr() as usize & 63)) & 63;
            for (enc_tier, tiles) in &encoded_by_tier {
                for &dec_tier in &tiers {
                    for off in [aligned_off, aligned_off + 4] {
                        buf.fill(0xAA);
                        decompress_and_unfilter_with_tier(
                            dec_tier,
                            tiles,
                            decompressor,
                            &mut buf[off..off + expected.len()],
                        )
                        .unwrap();
                        assert_eq!(
                            &buf[off..off + expected.len()],
                            expected.as_slice(),
                            "cross-tier decode mismatch enc={enc_tier:?} dec={dec_tier:?} off={off} ({format:?})"
                        );
                    }
                }
            }
        }

        // 2. Hybrid translucent `256x256` mixed text/photo frame with varying alpha:
        //    cross-tier encode/decode preserves bit-exact alpha and text quadrants.
        let meta_256 = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Argb8888,
        };
        let mut hybrid_frame = vec![0u8; 256 * 256 * 4];
        fill_ui_text(&mut hybrid_frame, 256, tr(0, 0, 128, 128), true);
        fill_smooth_photo(&mut hybrid_frame, 256, tr(128, 0, 128, 128), 0xFF);
        fill_smooth_photo(&mut hybrid_frame, 256, tr(0, 128, 256, 128), 0xFF);
        for y in 0..256usize {
            for x in 0..256usize {
                if x >= 128 || y >= 128 {
                    hybrid_frame[(y * 256 + x) * 4 + 3] = ((x + y * 3) & 0xFF) as u8;
                }
            }
        }
        let hptr = hybrid_frame.as_ptr();
        // SAFETY: `hybrid_frame` outlives `hbp`.
        let hbp = unsafe { BufferPointer::new(&hptr, hybrid_frame.len()) };
        for &enc_tier in &tiers {
            let tiles = filter_and_compress_with_tier(
                enc_tier,
                hbp,
                meta_256,
                CompressionMode::hybrid_default(),
                compressor,
            );
            for &dec_tier in &tiers {
                let mut out = vec![0x55u8; hybrid_frame.len()];
                decompress_and_unfilter_with_tier(dec_tier, &tiles, decompressor, &mut out)
                    .unwrap();
                assert!(
                    rect_psnr_rgb(&hybrid_frame, &out, 256, tr(0, 0, 128, 128)).is_infinite(),
                    "hybrid text quadrant mismatch enc={enc_tier:?} dec={dec_tier:?}"
                );
                for (i, (got, exp)) in out
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(hybrid_frame.as_chunks::<4>().0.iter())
                    .enumerate()
                {
                    assert_eq!(
                        got[3], exp[3],
                        "hybrid alpha mismatch at px {i} enc={enc_tier:?} dec={dec_tier:?}"
                    );
                }
            }
        }

        // 3. Incremental shadow diff + encode parity across all tiers.
        let inc_meta = BufferMetadata {
            width: 300,
            height: 280,
            stride: 300 * 4,
            format: BufferFormat::Argb8888,
        };
        let mut edited = lossless_frame.clone();
        edited[(10 * 300 + 20) * 4 + 3] ^= 0x40; // alpha-only change in TL quadrant
        edited[(200 * 300 + 270) * 4] ^= 0x33; // RGB change in right clipped quadrant
        let eptr = edited.as_ptr();
        // SAFETY: `edited` outlives `ebp`.
        let ebp = unsafe { BufferPointer::new(&eptr, edited.len()) };

        let mut ref_dirty = None;
        let mut ref_shadow: Option<Vec<u8>> = None;
        for &tier in &tiers {
            let mut shadow = crate::filtering::ShadowBuffer::from_pixels(lossless_frame.clone());
            let mut streaming = None;
            let dirty = filter_and_compress_incremental_streaming_with_tier(
                tier,
                ebp,
                1,
                2,
                inc_meta,
                CompressionMode::Lossless,
                None,
                &mut shadow,
                None,
                FrameHints::default(),
                None,
                compressor,
                |s| streaming = Some(s),
            )
            .dirty_tiles;
            assert!(streaming.is_some());
            assert_eq!(
                shadow.pixels(),
                edited.as_slice(),
                "shadow sync mismatch for {tier:?}"
            );
            if let Some(prev_dirty) = &ref_dirty {
                assert_eq!(&dirty, prev_dirty, "dirty rects mismatch for {tier:?}");
            } else {
                ref_dirty = Some(dirty);
            }
            if let Some(prev_shadow) = &ref_shadow {
                assert_eq!(
                    shadow.pixels(),
                    prev_shadow.as_slice(),
                    "shadow parity mismatch for {tier:?}"
                );
            } else {
                ref_shadow = Some(shadow.into_pixels());
            }
        }
    });
}

#[test]
fn test_chroma_bleed_2x2_all_tiers_miri_safe() {
    struct CheckPair<'a> {
        r0: &'a [Vec4u8],
        r1: &'a [Vec4u8],
    }
    impl crate::filtering::arch::WithRowKernel for CheckPair<'_> {
        type Output = bool;
        fn call<K: RowKernel>(self, kernel: K) -> bool {
            // SAFETY: `r0` and `r1` have equal length `tw` of initialized pixels.
            unsafe {
                kernel.has_chroma_bleed_2x2_row_pair(
                    self.r0.as_ptr(),
                    self.r1.as_ptr(),
                    self.r0.len(),
                )
            }
        }
    }

    let base = Vec4u8(128, 128, 128, 0xFF);
    let u_below = Vec4u8(241, 128, 127, 0xFF); // u_rng = 340
    let u_hit = Vec4u8(242, 128, 129, 0xFF); // u_rng = 341
    let v_below = Vec4u8(127, 128, 217, 0xFF); // v_rng = 268
    let v_hit = Vec4u8(129, 128, 218, 0xFF); // v_rng = 269
    // Anti-correlated red↔cyan edge: `|bg_rng|=80, |rg_rng|=70` but `v_rng=290 >= 269`.
    let cyan = Vec4u8(180, 128, 80, 0xFF);
    let red = Vec4u8(100, 128, 150, 0xFF);

    let tiers = arch::Tier::supported_tiers();
    let widths: &[usize] = if cfg!(miri) {
        &[1, 2, 7, 17, 69, 133]
    } else {
        &[0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 69, 133, 256]
    };
    for &tier in &tiers {
        for &tw in widths {
            let mut r0 = vec![base; tw];
            let mut r1 = vec![base; tw];
            assert!(!tier.dispatch_out_of_line(CheckPair { r0: &r0, r1: &r1 }));

            let w2 = tw & !1;
            if w2 >= 2 {
                let last = w2 - 2;
                r0[last + 1] = u_below;
                assert!(!tier.dispatch_out_of_line(CheckPair { r0: &r0, r1: &r1 }));
                r0[last + 1] = u_hit;
                assert!(tier.dispatch_out_of_line(CheckPair { r0: &r0, r1: &r1 }));
                r0[last + 1] = base;

                r1[last] = v_below;
                assert!(!tier.dispatch_out_of_line(CheckPair { r0: &r0, r1: &r1 }));
                r1[last] = v_hit;
                assert!(tier.dispatch_out_of_line(CheckPair { r0: &r0, r1: &r1 }));
                r1[last] = base;

                r0[0] = cyan;
                r1[1] = red;
                assert!(tier.dispatch_out_of_line(CheckPair { r0: &r0, r1: &r1 }));
            }
        }

        // Strided 2D scan with odd width + odd height (`69x19` inside stride `80`).
        let stride = 80usize;
        let tw = 69usize;
        let th = 19usize;
        let mut buf = vec![base; stride * th];
        // Odd bottom row (`ry = 18`) and odd rightmost col (`x = 68`) are outside
        // `2x2` blocks and must not trigger.
        buf[18 * stride + 4] = Vec4u8(255, 0, 0, 0xFF);
        buf[2 * stride + 68] = Vec4u8(0, 0, 255, 0xFF);
        // SAFETY: `buf` has `stride * th` initialized pixels (`stride >= tw`).
        assert!(!unsafe {
            crate::filtering::palette::has_chroma_bleed_2x2_raw(tier, buf.as_ptr(), stride, tw, th)
        });

        // Placing a threshold hit in the final aligned `2x2` block (`ry=16..18, x=66..68`)
        // must trigger.
        buf[17 * stride + 67] = v_hit;
        // SAFETY: `buf` has `stride * th` initialized pixels (`stride >= tw`).
        assert!(unsafe {
            crate::filtering::palette::has_chroma_bleed_2x2_raw(tier, buf.as_ptr(), stride, tw, th)
        });
    }
}

#[test]
fn test_guillotine_strip_and_cut_all_tiers_miri_safe() {
    struct CheckStripRow<'a> {
        row: &'a [Vec4u8],
        shift: u32,
    }
    impl crate::filtering::arch::WithRowKernel for CheckStripRow<'_> {
        type Output = (
            [u16; 16],
            [u16; 16],
            [u16; 16],
            (usize, usize, usize, usize),
        );
        fn call<K: RowKernel>(self, kernel: K) -> Self::Output {
            let mut sm = [0u16; 16];
            let mut mid = [0u16; 16];
            let mut sh = [0u16; 16];
            // SAFETY: `self.row` has length `2..=128` of initialized pixels and `shift` is 3 or 4.
            let totals = unsafe {
                kernel.scan_guillotine_strip_row(
                    self.row.as_ptr(),
                    self.row.len(),
                    self.shift,
                    &mut sm,
                    &mut mid,
                    &mut sh,
                )
            };
            (sm, mid, sh, totals)
        }
    }

    let tiers = arch::Tier::supported_tiers();
    let widths: &[usize] = if cfg!(miri) {
        &[2, 5, 9, 17, 33, 69, 128]
    } else {
        &[
            2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 64, 69, 96, 127, 128,
        ]
    };

    for &tw in widths {
        // Mix smooth (`d<=3`), mid (`4..=39`), sharp (`d>=40`), and consecutive
        // sharp edges straddling SIMD 4/8/16-pixel seams plus varying alpha bytes
        // (which must be ignored).
        let mut row = vec![Vec4u8(100, 100, 100, 0x11); tw];
        for (x, px) in row.iter_mut().enumerate() {
            let v = match x % 11 {
                0..=2 => 100u8,
                3 => 103u8, // smooth (d = 3)
                4 => 107u8, // mid (d = 4)
                5 => 146u8, // mid (d = 39)
                6 => 186u8, // sharp (d = 40)
                7 => 226u8, // consecutive sharp across x=7/8 seam
                8 => 100u8, // consecutive sharp across x=8/9 seam
                9 => 150u8, // sharp
                _ => 150u8, // smooth
            };
            *px = Vec4u8(
                v,
                v.wrapping_add((x & 1) as u8),
                100,
                ((x * 29) & 0xFF) as u8,
            );
        }
        // Force consecutive sharp pairs straddling `x = 15..18` and `x = 31..34`.
        for seam in [15usize, 31, 63] {
            if seam + 2 < tw {
                row[seam] = Vec4u8(10, 10, 10, 0xFF);
                row[seam + 1] = Vec4u8(90, 10, 10, 0x00);
                row[seam + 2] = Vec4u8(170, 10, 10, 0x7F);
            }
        }
        for shift in [3u32, 4u32] {
            let mut exp_sm = [0u16; 16];
            let mut exp_mid = [0u16; 16];
            let mut exp_sh = [0u16; 16];
            // SAFETY: `row` has `2..=128` initialized pixels and `shift` is 3 or 4.
            let exp_tot = unsafe {
                crate::filtering::palette::scan_guillotine_strip_row_scalar(
                    row.as_ptr(),
                    tw,
                    shift,
                    &mut exp_sm,
                    &mut exp_mid,
                    &mut exp_sh,
                )
            };
            for &tier in &tiers {
                let (got_sm, got_mid, got_sh, got_tot) =
                    tier.dispatch_out_of_line(CheckStripRow { row: &row, shift });
                assert_eq!(
                    got_sm, exp_sm,
                    "sx_sm mismatch tier={tier:?} tw={tw} shift={shift}"
                );
                assert_eq!(
                    got_mid, exp_mid,
                    "sx_mid mismatch tier={tier:?} tw={tw} shift={shift}"
                );
                assert_eq!(
                    got_sh, exp_sh,
                    "sx_sh mismatch tier={tier:?} tw={tw} shift={shift}"
                );
                assert_eq!(
                    got_tot, exp_tot,
                    "row totals mismatch tier={tier:?} tw={tw} shift={shift}"
                );
            }
        }
    }

    // End-to-end `find_guillotine_cut` + `has_crisp_edges` across all tiers on
    // a compact odd-width (`69x64`) rect with a sharp text top (`y < 24`) and
    // broadband mid-delta photo bottom (`y >= 24`).
    let stride = 80usize;
    let tw = 69usize;
    let th = 64usize;
    let mut img_buf = vec![Vec4u8(240, 240, 240, 0xFF); stride * th];
    for ry in 0..24usize {
        for rx in 0..tw {
            // Crisp alternating text strokes every 8 px (`d = 200 >= 40`).
            let dark = (rx / 4) % 2 == 1 && (ry % 4) < 3;
            img_buf[ry * stride + rx] = if dark {
                Vec4u8(40, 40, 40, 0xFF)
            } else {
                Vec4u8(240, 240, 240, 0xFF)
            };
        }
    }
    let tri = |v: usize| -> u8 {
        let m = v % 400;
        if m < 200 { m as u8 } else { (400 - m) as u8 }
    };
    for ry in 24..th {
        for rx in 0..tw {
            // Broadband mid-range triangle texture (`d = 11..=19`, zero sharp wraparound jumps).
            let b = tri(rx * 15 + ry * 7);
            let g = tri(rx * 11 + ry * 13);
            let r = tri(rx * 19 + ry * 5);
            img_buf[ry * stride + rx] = Vec4u8(b, g, r, 0xFF);
        }
    }
    let ptr = img_buf.as_ptr();
    // SAFETY: `img_buf` outlives `bp`.
    let bp = unsafe { BufferPointer::new(&ptr, img_buf.len()) };
    let img = crate::filtering::view::ImagePointer::new(bp, stride, th, stride);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };
    for &tier in &tiers {
        let cut = crate::filtering::palette::find_guillotine_cut(tier, img, rect, 8, 16, true)
            .expect("expected horizontal guillotine cut");
        assert!(cut.axis_y && cut.pos == 24 && cut.text_first, "got {cut:?}");
        let (ts_rect, ph_rect) = cut.split_rects(rect);
        assert!(crate::filtering::palette::has_crisp_edges(
            tier, img, ts_rect
        ));
        assert!(!crate::filtering::palette::has_crisp_edges(
            tier, img, ph_rect
        ));
    }
}
