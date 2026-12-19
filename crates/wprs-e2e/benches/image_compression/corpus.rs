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

use std::fs;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::path::PathBuf;

use png::BitDepth;
use png::ColorType;
use png::Decoder;
use png::Transformations;
use rkyv::util::AlignedVec;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;

pub const WIDTH_4K: usize = 3840;
pub const HEIGHT_4K: usize = 2160;
pub const WIDTH_1080P: usize = 1920;
pub const HEIGHT_1080P: usize = 1080;

/// Loaded or synthesized BGRA frame buffer aligned to 64 bytes.
#[derive(Clone)]
pub struct ImageBuf {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub format: BufferFormat,
    pub bgra: AlignedVec<64>,
}

impl ImageBuf {
    pub fn metadata(&self) -> BufferMetadata {
        BufferMetadata {
            width: i32::try_from(self.width).unwrap(),
            height: i32::try_from(self.height).unwrap(),
            stride: i32::try_from(self.width * 4).unwrap(),
            format: self.format,
        }
    }

    pub fn raw_bytes(&self) -> u64 {
        (self.width * self.height * 4) as u64
    }
}

pub fn alloc_aligned_bgra(len: usize) -> AlignedVec<64> {
    let mut out = AlignedVec::<64>::with_capacity(len);
    out.resize(len, 0);
    out
}

pub fn to_aligned_bgra(src: &[u8]) -> AlignedVec<64> {
    let mut out = AlignedVec::<64>::with_capacity(src.len());
    out.extend_from_slice(src);
    out
}

/// Decodes any valid PNG (1/2/4/8/16-bit, grayscale, indexed/palette, RGB, or
/// RGBA) into 8-bit BGRA and tags [`BufferFormat::Argb8888`] iff any pixel has
/// `alpha != 0xFF` (otherwise [`BufferFormat::Xrgb8888`]).
pub fn load_png(path: &Path) -> ImageBuf {
    let file = File::open(path)
        .unwrap_or_else(|err| panic!("Failed to open PNG {}: {err}", path.display()));
    let mut decoder = Decoder::new(BufReader::new(file));
    decoder.set_transformations(
        Transformations::EXPAND | Transformations::STRIP_16 | Transformations::ALPHA,
    );
    let mut reader = decoder
        .read_info()
        .unwrap_or_else(|err| panic!("Failed to parse PNG info {}: {err}", path.display()));
    let buf_size = reader
        .output_buffer_size()
        .unwrap_or_else(|| panic!("PNG {} exceeds output buffer size limits.", path.display()));
    let mut raw_buf = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut raw_buf)
        .unwrap_or_else(|err| panic!("Failed to decode PNG frame {}: {err}", path.display()));
    assert_eq!(
        info.bit_depth,
        BitDepth::Eight,
        "PNG {} did not normalize to 8-bit samples.",
        path.display()
    );
    assert!(
        info.width > 0 && info.height > 0,
        "PNG {} has zero dimensions.",
        path.display()
    );

    let width = info.width as usize;
    let height = info.height as usize;
    let raw = &raw_buf[..info.buffer_size()];
    let mut bgra = AlignedVec::<64>::with_capacity(width * height * 4);
    let mut has_translucent = false;

    match info.color_type {
        ColorType::Rgba => {
            for px in raw.as_chunks::<4>().0 {
                if px[3] != 0xFF {
                    has_translucent = true;
                }
                bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        },
        ColorType::Rgb => {
            for px in raw.as_chunks::<3>().0 {
                bgra.extend_from_slice(&[px[2], px[1], px[0], 0xFF]);
            }
        },
        ColorType::GrayscaleAlpha => {
            for px in raw.as_chunks::<2>().0 {
                if px[1] != 0xFF {
                    has_translucent = true;
                }
                bgra.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        },
        ColorType::Grayscale => {
            for &g in raw {
                bgra.extend_from_slice(&[g, g, g, 0xFF]);
            }
        },
        ColorType::Indexed => {
            unreachable!("PNG indexed images are expanded by Transformations::EXPAND | ALPHA.");
        },
    }

    assert_eq!(
        bgra.len(),
        width * height * 4,
        "Decoded PNG {} pixel byte count mismatch.",
        path.display()
    );

    let name = path
        .file_name()
        .expect("PNG path must have a file name.")
        .to_string_lossy()
        .into_owned();
    let format = if has_translucent {
        BufferFormat::Argb8888
    } else {
        BufferFormat::Xrgb8888
    };

    ImageBuf {
        name,
        width,
        height,
        format,
        bgra,
    }
}

/// Loads all `.png` files in `dir` sorted deterministically by basename.
pub fn load_image_dir(dir: &Path) -> Vec<ImageBuf> {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!(
            "Failed to read WPRS_BENCH_IMAGE_DIR {}: {err}",
            dir.display()
        )
    });
    let mut png_paths: Vec<(String, PathBuf)> = entries
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        })
        .map(|path| {
            let name = path
                .file_name()
                .expect("PNG path must have a file name.")
                .to_string_lossy()
                .into_owned();
            (name, path)
        })
        .collect();

    png_paths.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    assert!(
        !png_paths.is_empty(),
        "WPRS_BENCH_IMAGE_DIR {} contains no .png files.",
        dir.display()
    );
    png_paths.iter().map(|(_, path)| load_png(path)).collect()
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn blend_pixel(dst: &mut [u8], fg: [u8; 3], alpha: u8) {
    let a = u16::from(alpha);
    let inv = 255 - a;
    dst[0] = ((u16::from(dst[0]) * inv + u16::from(fg[0]) * a + 127) / 255) as u8;
    dst[1] = ((u16::from(dst[1]) * inv + u16::from(fg[1]) * a + 127) / 255) as u8;
    dst[2] = ((u16::from(dst[2]) * inv + u16::from(fg[2]) * a + 127) / 255) as u8;
    dst[3] = 0xFF;
}

/// Renders one deterministic anti-aliased 5x7 glyph bitmap scaled 2x (`10x14`)
/// using a pseudo-random glyph mask keyed by `glyph_id`.
fn paint_glyph_10x14(
    buf: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    gx: usize,
    gy: usize,
    glyph_id: u64,
    fg_bgr: [u8; 3],
) {
    let bits = mix64(glyph_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for row in 0..7usize {
        let dy0 = gy + row * 2;
        if dy0 + 1 >= height {
            break;
        }
        // Keep vertical stems coherent so glyphs resemble real text strokes.
        let row_bits = ((bits >> (row * 5)) & 0x1F) | ((bits >> (35 + (row & 3))) & 0x09);
        for col in 0..5usize {
            if (row_bits & (1 << col)) == 0 {
                continue;
            }
            let dx0 = gx + col * 2;
            if dx0 + 2 >= width {
                break;
            }
            for sy in 0..2usize {
                let off = (dy0 + sy) * stride + dx0 * 4;
                blend_pixel(&mut buf[off..off + 4], fg_bgr, 240);
                blend_pixel(&mut buf[off + 4..off + 8], fg_bgr, 200);
                blend_pixel(&mut buf[off + 8..off + 12], fg_bgr, 72);
            }
        }
    }
}

/// Fills a rectangular region with unique per-line syntax-highlighted code so
/// no horizontal or vertical repetition occurs across lines or split panes.
fn fill_unique_code_pane(
    buf: &mut [u8],
    stride: usize,
    canvas_w: usize,
    canvas_h: usize,
    x0: usize,
    y0: usize,
    pane_w: usize,
    pane_h: usize,
    pane_seed: u64,
    dark_theme: bool,
) {
    let x1 = (x0 + pane_w).min(canvas_w);
    let y1 = (y0 + pane_h).min(canvas_h);
    let bg = if dark_theme {
        [0x24, 0x1F, 0x1D, 0xFF]
    } else {
        [0xFA, 0xF8, 0xF5, 0xFF]
    };
    let gutter_bg = if dark_theme {
        [0x1C, 0x18, 0x16, 0xFF]
    } else {
        [0xEC, 0xEA, 0xE6, 0xFF]
    };
    let palette_bgr: [[u8; 3]; 6] = if dark_theme {
        [
            [0xDC, 0xD8, 0xD0],
            [0xE8, 0xAF, 0x61],
            [0x79, 0xC3, 0x98],
            [0x75, 0x6C, 0xE0],
            [0xD2, 0xA8, 0xFF],
            [0x88, 0x84, 0x7E],
        ]
    } else {
        [
            [0x28, 0x26, 0x24],
            [0xB0, 0x50, 0x10],
            [0x20, 0x78, 0x28],
            [0x28, 0x20, 0xB8],
            [0x98, 0x28, 0x78],
            [0x70, 0x6E, 0x6A],
        ]
    };

    let gutter_w = 64usize.min(x1.saturating_sub(x0));
    for y in y0..y1 {
        let row_off = y * stride;
        for x in x0..x1 {
            let px = if x < x0 + gutter_w { gutter_bg } else { bg };
            let off = row_off + x * 4;
            buf[off..off + 4].copy_from_slice(&px);
        }
    }

    let line_h = 20usize;
    let total_lines = (y1 - y0) / line_h;
    for line in 0..total_lines {
        let ly = y0 + line * line_h + 3;
        let line_hash = mix64(pane_seed ^ ((line as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));
        // Line number digits in gutter.
        let mut n = line + 1;
        for d in (0..4usize).rev() {
            let gx = x0 + 8 + d * 11;
            if gx + 12 < x0 + gutter_w {
                paint_glyph_10x14(
                    buf,
                    stride,
                    canvas_w,
                    canvas_h,
                    gx,
                    ly,
                    0x100 + (n % 10) as u64,
                    palette_bgr[5],
                );
            }
            n /= 10;
        }

        // Indented syntax tokens across the code line.
        let indent = ((line_hash & 7) as usize) * 24;
        let mut cx = x0 + gutter_w + 12 + indent;
        let n_tokens = 3 + ((line_hash >> 8) & 7) as usize;
        for tok in 0..n_tokens {
            let tok_hash = mix64(line_hash ^ ((tok as u64) << 17) ^ pane_seed);
            let tok_len = 2 + ((tok_hash & 7) as usize);
            let fg = palette_bgr[((tok_hash >> 4) as usize) % palette_bgr.len()];
            for ch in 0..tok_len {
                if cx + 14 >= x1 {
                    break;
                }
                let glyph_id = mix64(tok_hash ^ ((ch as u64).wrapping_mul(31))) % 64;
                paint_glyph_10x14(buf, stride, canvas_w, canvas_h, cx, ly, glyph_id, fg);
                cx += 11;
            }
            cx += 12;
            if cx + 16 >= x1 {
                break;
            }
        }
    }
}

/// Fills a rectangular region with deterministic non-repeating photographic
/// gradients, soft bokeh blobs, and fine organic noise.
fn fill_unique_photo_region(
    buf: &mut [u8],
    stride: usize,
    canvas_w: usize,
    canvas_h: usize,
    x0: usize,
    y0: usize,
    region_w: usize,
    region_h: usize,
    seed: u64,
) {
    let x1 = (x0 + region_w).min(canvas_w);
    let y1 = (y0 + region_h).min(canvas_h);
    let w_f = region_w.max(1) as f32;
    let h_f = region_h.max(1) as f32;
    let phase_a = ((seed & 0xFF) as f32) * 0.04;
    let phase_b = (((seed >> 8) & 0xFF) as f32) * 0.05;
    let phase_c = (((seed >> 16) & 0xFF) as f32) * 0.03;

    // 8 deterministic bokeh/subject blobs positioned uniquely per seed.
    let mut blobs = [(0.0f32, 0.0f32, 0.0f32, [0.0f32; 3]); 8];
    for (idx, blob) in blobs.iter_mut().enumerate() {
        let h = mix64(seed ^ ((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let bx = ((h & 0xFFFF) as f32) / 65535.0;
        let by = (((h >> 16) & 0xFFFF) as f32) / 65535.0;
        let rad = 0.06 + ((((h >> 32) & 0xFF) as f32) / 255.0) * 0.14;
        let cb = (((h >> 40) & 0xFF) as f32) * 0.8 + 40.0;
        let cg = (((h >> 48) & 0xFF) as f32) * 0.8 + 40.0;
        let cr = (((h >> 56) & 0xFF) as f32) * 0.8 + 40.0;
        *blob = (bx, by, rad * rad, [cb, cg, cr]);
    }

    for y in y0..y1 {
        let ny = ((y - y0) as f32) / h_f;
        let sin_y1 = (ny * 9.3 + phase_a).sin();
        let cos_y2 = (ny * 23.7 + phase_b).cos();
        let row_off = y * stride;
        let row_seed = mix64(seed ^ ((y as u64).wrapping_mul(0x517C_C1B7_2722_0A95)));

        for x in x0..x1 {
            let nx = ((x - x0) as f32) / w_f;
            let wave1 = (nx * 11.1 + phase_b + sin_y1 * 1.4).sin();
            let wave2 = ((nx * 19.3 - ny * 17.1) + phase_c).cos();
            let wave3 = ((nx * 41.0 + cos_y2 * 0.8) + ny * 31.0).sin();

            let mut b = 85.0 + 65.0 * (1.0 - ny) + 34.0 * wave1 + 22.0 * wave2 + 12.0 * wave3;
            let mut g = 75.0 + 70.0 * nx + 28.0 * wave2 - 20.0 * sin_y1 + 14.0 * wave3;
            let mut r = 90.0 + 75.0 * ny + 32.0 * wave1 - 24.0 * cos_y2 - 10.0 * wave3;

            for &(bx, by, r2, col) in &blobs {
                let dx = nx - bx;
                let dy = ny - by;
                let d2 = dx * dx + dy * dy;
                if d2 < r2 {
                    let w = 1.0 - (d2 / r2);
                    let w = w * w * 0.65;
                    b = b * (1.0 - w) + col[0] * w;
                    g = g * (1.0 - w) + col[1] * w;
                    r = r * (1.0 - w) + col[2] * w;
                }
            }

            // Deterministic high-frequency sensor grain (keyed by (x, y, seed)).
            let grain_bits = mix64(row_seed ^ (x as u64).wrapping_mul(0x2545_F491_4F6C_DD1D));
            let gb = ((grain_bits & 0x0F) as i32 - 8) as f32;
            let gg = (((grain_bits >> 4) & 0x0F) as i32 - 8) as f32;
            let gr = (((grain_bits >> 8) & 0x0F) as i32 - 8) as f32;

            let off = row_off + x * 4;
            buf[off] = (b + gb).clamp(0.0, 255.0) as u8;
            buf[off + 1] = (g + gg).clamp(0.0, 255.0) as u8;
            buf[off + 2] = (r + gr).clamp(0.0, 255.0) as u8;
            buf[off + 3] = 0xFF;
        }
    }
}

/// Renders a full non-repeating synthetic desktop mixing crisp UI chrome,
/// text/code cards, and embedded photographic panels.
fn fill_unique_desktop(buf: &mut [u8], w: usize, h: usize, seed: u64) {
    let stride = w * 4;
    let dark = (seed & 1) == 1;
    let sidebar_w = (w / 10).min(360);
    let right_w = w / 3;
    let center_x = sidebar_w;
    let center_w = w.saturating_sub(sidebar_w + right_w);

    // Left navigation pane.
    fill_unique_code_pane(buf, stride, w, h, 0, 0, sidebar_w, h, seed ^ 0x11, dark);

    // Center web/document feed alternating text blocks and photographic hero cards.
    fill_unique_code_pane(
        buf,
        stride,
        w,
        h,
        center_x,
        0,
        center_w,
        h,
        seed ^ 0x22,
        !dark,
    );
    let card_margin = 36usize;
    let card_w = center_w.saturating_sub(card_margin * 2);
    let mut y = 88usize;
    let mut card_idx = 0u64;
    while y + 360 < h && card_w >= 128 {
        fill_unique_photo_region(
            buf,
            stride,
            w,
            h,
            center_x + card_margin,
            y,
            card_w,
            340,
            seed ^ (card_idx.wrapping_mul(0x101) + 0x55),
        );
        y += 620;
        card_idx += 1;
    }

    // Right split pane with mixed photo thumbnail and distinct text feed.
    let right_x = center_x + center_w;
    fill_unique_code_pane(buf, stride, w, h, right_x, 0, right_w, h, seed ^ 0x33, dark);
    if right_w > 96 && h > 540 {
        fill_unique_photo_region(
            buf,
            stride,
            w,
            h,
            right_x + 28,
            120,
            right_w - 56,
            400,
            seed ^ 0x77,
        );
    }

    // Crisp vertical pane splitters.
    for &sx in &[sidebar_w, right_x] {
        if sx < w {
            for row in 0..h {
                let off = row * stride + sx * 4;
                buf[off..off + 4].copy_from_slice(&[0x48, 0x48, 0x50, 0xFF]);
            }
        }
    }
}

/// Copies a non-overlapping rectangle from `src` into `dst` (opaque BGRA).
fn blit_opaque_region(
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    dst_x: usize,
    dst_y: usize,
    src: &ImageBuf,
    src_x: usize,
    src_y: usize,
    copy_w: usize,
    copy_h: usize,
) {
    let dst_stride = dst_w * 4;
    let src_stride = src.width * 4;
    let cw = copy_w
        .min(dst_w.saturating_sub(dst_x))
        .min(src.width.saturating_sub(src_x));
    let ch = copy_h
        .min(dst_h.saturating_sub(dst_y))
        .min(src.height.saturating_sub(src_y));
    for ry in 0..ch {
        let s_off = (src_y + ry) * src_stride + src_x * 4;
        let d_off = (dst_y + ry) * dst_stride + dst_x * 4;
        let s_row = &src.bgra[s_off..s_off + cw * 4];
        let d_row = &mut dst[d_off..d_off + cw * 4];
        d_row.copy_from_slice(s_row);
        if src.format == BufferFormat::Argb8888 {
            for px in d_row.as_chunks_mut::<4>().0 {
                px[3] = 0xFF;
            }
        }
    }
}

/// Estimates how photographic (smooth non-zero gradients vs flat solid UI/text)
/// an image is by sampling horizontal adjacent RGB deltas on a coarse grid.
fn smooth_gradient_score(img: &ImageBuf) -> u64 {
    let step_x = (img.width / 64).max(1);
    let step_y = (img.height / 64).max(1);
    let stride = img.width * 4;
    let mut smooth_non_flat = 0u64;
    let mut sharp_edges = 0u64;
    let mut y = 0usize;
    while y < img.height {
        let row = y * stride;
        let mut x = 1usize;
        while x < img.width {
            let p0 = row + (x - 1) * 4;
            let p1 = row + x * 4;
            let db = img.bgra[p0].abs_diff(img.bgra[p1]);
            let dg = img.bgra[p0 + 1].abs_diff(img.bgra[p1 + 1]);
            let dr = img.bgra[p0 + 2].abs_diff(img.bgra[p1 + 2]);
            let max_d = db.max(dg).max(dr);
            if (1..=24).contains(&max_d) {
                smooth_non_flat += 1;
            } else if max_d >= 48 {
                sharp_edges += 1;
            }
            x += step_x;
        }
        y += step_y;
    }
    smooth_non_flat
        .saturating_mul(4)
        .saturating_sub(sharp_edges)
}

/// Holds loaded real PNG images (when `WPRS_BENCH_IMAGE_DIR` is set) and builds
/// non-tiling multi-pane desktop, editor, popup, and video canvases on demand.
pub struct Corpus {
    images: Vec<ImageBuf>,
}

impl Corpus {
    pub fn empty() -> Self {
        Self { images: Vec::new() }
    }

    pub fn from_dir(dir: &Path) -> Self {
        Self {
            images: load_image_dir(dir),
        }
    }

    pub fn images(&self) -> &[ImageBuf] {
        &self.images
    }

    /// Composites distinct corpus images/slices from `order` side-by-side
    /// without horizontal or vertical tiling; any uncovered region keeps
    /// deterministic non-repeating synthetic content.
    fn composite_ordered(
        &self,
        w: usize,
        h: usize,
        order: &[usize],
        seed: u64,
        photo_background: bool,
    ) -> AlignedVec<64> {
        let mut out = alloc_aligned_bgra(w * h * 4);
        if photo_background {
            fill_unique_photo_region(&mut out, w * 4, w, h, 0, 0, w, h, seed);
        } else {
            fill_unique_desktop(&mut out, w, h, seed);
        }

        if order.is_empty() {
            return out;
        }

        let n = order.len();
        let mut x = 0usize;
        let mut col = 0usize;
        while x < w {
            let img_idx = order[col % n];
            let wrap = col / n;
            let src = &self.images[img_idx];
            let src_y = wrap * h;
            let pane_w = src.width.min(w - x);

            if src_y < src.height {
                let first_h = (src.height - src_y).min(h);
                blit_opaque_region(&mut out, w, h, x, 0, src, 0, src_y, pane_w, first_h);

                // If the image is shorter than `h`, stack a distinct image below
                // rather than repeating rows vertically.
                if first_h < h && n > 1 {
                    let ext_src = &self.images[order[(col + 1) % n]];
                    let rem_h = (h - first_h).min(ext_src.height);
                    let ext_w = pane_w.min(ext_src.width);
                    blit_opaque_region(&mut out, w, h, x, first_h, ext_src, 0, 0, ext_w, rem_h);
                }
            }

            x += pane_w;
            if x + 2 <= w {
                for row in 0..h {
                    let off = row * w * 4 + x * 4;
                    out[off..off + 4].copy_from_slice(&[0x3A, 0x3A, 0x42, 0xFF]);
                }
                x += 2;
            }
            col += 1;
        }
        out
    }

    fn composite_canvas(
        &self,
        w: usize,
        h: usize,
        start_idx: usize,
        seed: u64,
        photo_background: bool,
    ) -> AlignedVec<64> {
        let n = self.images.len();
        let order: Vec<usize> = (0..n).map(|i| (start_idx + i) % n).collect();
        self.composite_ordered(w, h, &order, seed, photo_background)
    }

    pub fn desktop_4k(&self) -> AlignedVec<64> {
        self.composite_canvas(WIDTH_4K, HEIGHT_4K, 0, 0xA101, false)
    }

    pub fn tall_desktop_4k(&self, extra_h: usize, start_idx: usize, seed: u64) -> AlignedVec<64> {
        self.composite_canvas(WIDTH_4K, HEIGHT_4K + extra_h, start_idx, seed, false)
    }

    /// Builds a non-tiling 4K editor canvas: when a tall editor/IDE PNG is
    /// present, places distinct non-overlapping vertical pages side-by-side;
    /// any remaining panes use unique per-line synthetic code.
    pub fn editor_4k(&self) -> AlignedVec<64> {
        let mut out = alloc_aligned_bgra(WIDTH_4K * HEIGHT_4K * 4);
        let stride = WIDTH_4K * 4;
        for pane in 0..4usize {
            let x0 = pane * 960;
            fill_unique_code_pane(
                &mut out,
                stride,
                WIDTH_4K,
                HEIGHT_4K,
                x0,
                0,
                960,
                HEIGHT_4K,
                0xED17_0000 + pane as u64,
                true,
            );
        }

        let editor_img = self
            .images
            .iter()
            .find(|img| {
                let lower = img.name.to_ascii_lowercase();
                lower.contains("sublime")
                    || lower.contains("ide")
                    || lower.contains("code")
                    || lower.contains("editor")
                    || lower.contains("terminal")
            })
            .or_else(|| self.images.last());

        if let Some(src) = editor_img {
            if src.width >= WIDTH_4K && src.height >= HEIGHT_4K {
                blit_opaque_region(
                    &mut out, WIDTH_4K, HEIGHT_4K, 0, 0, src, 0, 0, WIDTH_4K, HEIGHT_4K,
                );
            } else {
                let mut x = 0usize;
                let mut page = 0usize;
                while x < WIDTH_4K {
                    let src_y = page * HEIGHT_4K;
                    if src_y >= src.height {
                        break;
                    }
                    let copy_w = src.width.min(WIDTH_4K - x);
                    let copy_h = (src.height - src_y).min(HEIGHT_4K);
                    blit_opaque_region(
                        &mut out, WIDTH_4K, HEIGHT_4K, x, 0, src, 0, src_y, copy_w, copy_h,
                    );
                    x += copy_w;
                    if x + 2 <= WIDTH_4K {
                        for row in 0..HEIGHT_4K {
                            let off = row * stride + x * 4;
                            out[off..off + 4].copy_from_slice(&[0x3E, 0x3E, 0x46, 0xFF]);
                        }
                        x += 2;
                    }
                    page += 1;
                }
            }
        }

        // Paint a 24px bottom status bar so cursor/typing status updates sit on
        // realistic editor chrome.
        let status_y = HEIGHT_4K - 24;
        for y in status_y..HEIGHT_4K {
            let row_off = y * stride;
            for x in 0..WIDTH_4K {
                let off = row_off + x * 4;
                out[off..off + 4].copy_from_slice(&[0x6A, 0x3D, 0x20, 0xFF]);
            }
        }
        out
    }

    pub fn popup_content(&self, pw: usize, ph: usize) -> AlignedVec<64> {
        let mut out = alloc_aligned_bgra(pw * ph * 4);
        fill_unique_code_pane(&mut out, pw * 4, pw, ph, 0, 0, pw, ph, 0x9090_0001, false);
        if let Some(src) = self.images.get(6 % self.images.len().max(1)) {
            let copy_w = pw.min(src.width);
            let copy_h = ph.min(src.height);
            blit_opaque_region(&mut out, pw, ph, 0, 0, src, 0, 0, copy_w, copy_h);
        }
        out
    }

    /// Builds a non-tiling rich photographic/web source canvas for multi-frame
    /// video panning benchmarks (`AV1` vs `Hybrid`), prioritizing images with
    /// smooth photographic gradients over dense small-text pages.
    pub fn panning_canvas(&self, w: usize, h: usize, seed: u64) -> AlignedVec<64> {
        let mut order: Vec<usize> = (0..self.images.len()).collect();
        order.sort_by(|&a, &b| {
            smooth_gradient_score(&self.images[b])
                .cmp(&smooth_gradient_score(&self.images[a]))
                .then_with(|| a.cmp(&b))
        });
        self.composite_ordered(w, h, &order, seed, true)
    }
}

/// Extracts a `(w, h)` viewport at `(ox, oy)` from a larger `(src_w, src_h)`
/// canvas.
pub fn crop_viewport(
    src: &[u8],
    src_w: usize,
    ox: usize,
    oy: usize,
    w: usize,
    h: usize,
) -> AlignedVec<64> {
    let src_stride = src_w * 4;
    let dst_stride = w * 4;
    let mut out = alloc_aligned_bgra(h * dst_stride);
    for ry in 0..h {
        let s_off = (oy + ry) * src_stride + ox * 4;
        let d_off = ry * dst_stride;
        out[d_off..d_off + dst_stride].copy_from_slice(&src[s_off..s_off + dst_stride]);
    }
    out
}

/// Paints a pinned 64px top browser/application tab bar with active tab
/// indicator (`active_tab` = 0 or 1).
pub fn paint_top_chrome(frame: &mut [u8], w: usize, h: usize, active_tab: usize) {
    let chrome_h = 64usize.min(h);
    let stride = w * 4;
    for y in 0..chrome_h {
        let row_off = y * stride;
        let bar_bg = if y < 36 {
            [0x34, 0x30, 0x2E, 0xFF]
        } else {
            [0x46, 0x42, 0x40, 0xFF]
        };
        for x in 0..w {
            let off = row_off + x * 4;
            frame[off..off + 4].copy_from_slice(&bar_bg);
        }
    }

    for tab in 0..2usize {
        let tx0 = 16 + tab * 240;
        let tx1 = (tx0 + 224).min(w);
        let fill = if tab == active_tab {
            [0x5E, 0x58, 0x55, 0xFF]
        } else {
            [0x3E, 0x3A, 0x38, 0xFF]
        };
        for y in 6..36usize.min(h) {
            let row_off = y * stride;
            for x in tx0..tx1 {
                let off = row_off + x * 4;
                frame[off..off + 4].copy_from_slice(&fill);
            }
        }
        let fg = if tab == active_tab {
            [0xF2, 0xF0, 0xEE]
        } else {
            [0xAE, 0xAA, 0xA6]
        };
        for ch in 0..8usize {
            paint_glyph_10x14(
                frame,
                stride,
                w,
                h,
                tx0 + 16 + ch * 12,
                14,
                0x7AB0 + (tab as u64) * 32 + ch as u64,
                fg,
            );
        }
    }
}

/// Blends a realistic floating overlay scrollbar thumb over the right edge of
/// the viewport (`x = w - 24 .. w - 8`).
pub fn paint_overlay_scrollbar(
    frame: &mut [u8],
    w: usize,
    h: usize,
    thumb_y: usize,
    thumb_h: usize,
) {
    let stride = w * 4;
    let x0 = w.saturating_sub(24);
    let x1 = w.saturating_sub(8);
    let y0 = thumb_y.min(h);
    let y1 = (thumb_y + thumb_h).min(h);
    for y in y0..y1 {
        let row_off = y * stride;
        let is_cap = y < y0 + 3 || y + 3 >= y1;
        let row_x0 = if is_cap { x0 + 2 } else { x0 };
        let row_x1 = if is_cap { x1.saturating_sub(2) } else { x1 };
        for x in row_x0..row_x1 {
            let off = row_off + x * 4;
            blend_pixel(&mut frame[off..off + 4], [0xD4, 0xD0, 0xCC], 175);
        }
    }
}

/// Overlays a modal/context popup with crisp border and 8px drop shadow.
pub fn paint_popup(
    base: &[u8],
    w: usize,
    h: usize,
    popup_pixels: &[u8],
    px: usize,
    py: usize,
    pw: usize,
    ph: usize,
) -> AlignedVec<64> {
    let mut out = to_aligned_bgra(base);
    let stride = w * 4;

    // 8px soft drop shadow around the popup footprint.
    let sy0 = py.saturating_sub(4);
    let sy1 = (py + ph + 10).min(h);
    let sx0 = px.saturating_sub(4);
    let sx1 = (px + pw + 10).min(w);
    for y in sy0..sy1 {
        let row_off = y * stride;
        for x in sx0..sx1 {
            if x >= px && x < px + pw && y >= py && y < py + ph {
                continue;
            }
            let off = row_off + x * 4;
            blend_pixel(&mut out[off..off + 4], [0x10, 0x10, 0x14], 96);
        }
    }

    // Popup body with 2px border.
    for ry in 0..ph {
        let dy = py + ry;
        if dy >= h {
            break;
        }
        let d_row = dy * stride;
        let s_row = ry * pw * 4;
        for rx in 0..pw {
            let dx = px + rx;
            if dx >= w {
                break;
            }
            let d_off = d_row + dx * 4;
            if ry < 2 || ry + 2 >= ph || rx < 2 || rx + 2 >= pw {
                out[d_off..d_off + 4].copy_from_slice(&[0x34, 0x32, 0x38, 0xFF]);
            } else {
                let s_off = s_row + rx * 4;
                out[d_off..d_off + 4].copy_from_slice(&popup_pixels[s_off..s_off + 4]);
            }
        }
    }
    out
}

/// Paints an active editor line highlight, bright I-beam cursor, and bottom
/// status-bar position indicator onto a copy of `base`.
pub fn paint_editor_cursor_and_highlight(
    base: &[u8],
    w: usize,
    h: usize,
    pane_x0: usize,
    pane_x1: usize,
    line_y: usize,
    line_h: usize,
    cursor_x: usize,
    step: usize,
) -> AlignedVec<64> {
    let mut out = to_aligned_bgra(base);
    let stride = w * 4;
    for y in line_y..(line_y + line_h).min(h) {
        let row_off = y * stride;
        for x in pane_x0..pane_x1.min(w) {
            let off = row_off + x * 4;
            out[off] = out[off].saturating_add(24);
            out[off + 1] = out[off + 1].saturating_add(18);
            out[off + 2] = out[off + 2].saturating_add(12);
        }
        for x in cursor_x..(cursor_x + 3).min(w) {
            let off = row_off + x * 4;
            out[off..off + 4].copy_from_slice(&[0xF8, 0xE8, 0x80, 0xFF]);
        }
    }

    // Update status-bar line/col indicator.
    let status_y = h.saturating_sub(20);
    for d in 0..3usize {
        paint_glyph_10x14(
            &mut out,
            stride,
            w,
            h,
            280 + d * 12,
            status_y,
            0x2000 + (step * 7 + d) as u64,
            [0xF0, 0xF0, 0xF0],
        );
    }
    out
}

/// Mutates an editor frame in place to insert one newly typed glyph, advance
/// the caret, and update the status-bar column counter.
pub fn paint_typed_glyph_step(
    frame: &mut [u8],
    w: usize,
    h: usize,
    base_x: usize,
    line_y: usize,
    step: usize,
) {
    let stride = w * 4;
    let gx = base_x + step * 11;
    // Clear previous caret column before drawing the newly typed glyph.
    for y in line_y..(line_y + 18).min(h) {
        let row_off = y * stride;
        for x in gx..(gx + 14).min(w) {
            let off = row_off + x * 4;
            frame[off..off + 4].copy_from_slice(&[0x24, 0x1F, 0x1D, 0xFF]);
        }
    }
    paint_glyph_10x14(
        frame,
        stride,
        w,
        h,
        gx,
        line_y + 2,
        0x3000 + (step as u64) * 13,
        [0xE4, 0xE0, 0xD8],
    );
    // Draw advancing caret at `gx + 11`.
    for y in line_y..(line_y + 18).min(h) {
        let row_off = y * stride;
        for x in (gx + 11)..(gx + 13).min(w) {
            let off = row_off + x * 4;
            frame[off..off + 4].copy_from_slice(&[0xF8, 0xE8, 0x80, 0xFF]);
        }
    }
    // Update column digit in status bar.
    let status_y = h.saturating_sub(20);
    for y in status_y..(status_y + 16).min(h) {
        let row_off = y * stride;
        for x in 320..344usize.min(w) {
            let off = row_off + x * 4;
            frame[off..off + 4].copy_from_slice(&[0x6A, 0x3D, 0x20, 0xFF]);
        }
    }
    paint_glyph_10x14(
        frame,
        stride,
        w,
        h,
        322,
        status_y,
        0x4000 + step as u64,
        [0xF0, 0xF0, 0xF0],
    );
}

/// Applies one mid-line typing step (insert for `dx > 0`, backspace/delete for
/// `dx < 0`) to a clean un-careted `line_buf` backing `[line_y, line_y + line_h)`
/// of `frame`, copies the updated line into `frame`, draws the advancing I-beam
/// caret, and updates the bottom status-bar column digit.
#[allow(clippy::too_many_arguments)]
pub fn paint_midline_typing_step(
    frame: &mut [u8],
    line_buf: &mut [u8],
    w: usize,
    h: usize,
    cursor_x: usize,
    line_x1: usize,
    line_y: usize,
    line_h: usize,
    dx: isize,
    step: usize,
) {
    let stride = w * 4;
    let shift = dx.unsigned_abs();
    assert!(line_x1 <= w && line_y + line_h <= h && cursor_x + shift < line_x1);
    let bg_off = (line_x1 - 1) * 4;
    let bg = [
        line_buf[bg_off],
        line_buf[bg_off + 1],
        line_buf[bg_off + 2],
        0xFF,
    ];
    let bg_luma = (u16::from(bg[0]) + u16::from(bg[1]) * 2 + u16::from(bg[2])) / 4;
    let fg = if bg_luma < 128 {
        [0xE4, 0xE0, 0xD8]
    } else {
        [0x28, 0x26, 0x24]
    };

    let new_caret_x = if dx > 0 {
        let copy_w = line_x1 - cursor_x - shift;
        for ry in 0..line_h {
            let row = ry * stride;
            let src = row + cursor_x * 4;
            line_buf.copy_within(src..src + copy_w * 4, row + (cursor_x + shift) * 4);
            for rx in 0..shift {
                let off = row + (cursor_x + rx) * 4;
                line_buf[off..off + 4].copy_from_slice(&bg);
            }
        }
        paint_glyph_10x14(
            line_buf,
            stride,
            w,
            line_h,
            cursor_x,
            2,
            0x5000 + (step as u64) * 19,
            fg,
        );
        cursor_x + shift
    } else {
        let dst_x = cursor_x.saturating_sub(shift);
        let copy_w = line_x1 - cursor_x;
        for ry in 0..line_h {
            let row = ry * stride;
            let src = row + cursor_x * 4;
            line_buf.copy_within(src..src + copy_w * 4, row + dst_x * 4);
            for rx in (dst_x + copy_w)..line_x1 {
                let off = row + rx * 4;
                line_buf[off..off + 4].copy_from_slice(&bg);
            }
        }
        dst_x
    };

    for ry in 0..line_h {
        let src_row = ry * stride;
        let dst_row = (line_y + ry) * stride;
        frame[dst_row..dst_row + stride].copy_from_slice(&line_buf[src_row..src_row + stride]);
        for x in new_caret_x..(new_caret_x + 2).min(w) {
            let off = dst_row + x * 4;
            frame[off..off + 4].copy_from_slice(&[0xF8, 0xE8, 0x80, 0xFF]);
        }
    }

    let status_y = h.saturating_sub(20);
    for y in status_y..(status_y + 16).min(h) {
        let row_off = y * stride;
        for x in 320..344usize.min(w) {
            let off = row_off + x * 4;
            frame[off..off + 4].copy_from_slice(&[0x6A, 0x3D, 0x20, 0xFF]);
        }
    }
    paint_glyph_10x14(
        frame,
        stride,
        w,
        h,
        322,
        status_y,
        0x4800 + step as u64,
        [0xF0, 0xF0, 0xF0],
    );
}

/// Composites a stationary translucent dark frosted-glass rectangle `[x0, x1) x [y0, y1)`
/// (`alpha_num / 256` blend toward `tint_bgr`) onto `frame`.
#[allow(clippy::too_many_arguments)]
pub fn paint_translucent_rect(
    frame: &mut [u8],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    tint_bgr: [u8; 3],
    alpha_num: u16,
) {
    let stride = w * 4;
    let inv = 256u16 - alpha_num;
    let x1 = x1.min(w);
    let y1 = y1.min(h);
    for y in y0..y1 {
        let row = y * stride;
        for x in x0..x1 {
            let o = row + x * 4;
            for c in 0..3usize {
                frame[o + c] = ((u16::from(frame[o + c]) * inv
                    + u16::from(tint_bgr[c]) * alpha_num)
                    >> 8) as u8;
            }
        }
    }
}

/// Applies deterministic `±1` LSB GPU dither to ~30% of RGB channels in `frame`
/// (simulating 10-bit->8-bit / color-managed display dithering that breaks
/// exact 16-px strip hashing while keeping pixels within `±1` LSB).
pub fn apply_lsb_dither(frame: &mut [u8], w: usize, h: usize, seed: u64) {
    let stride = w * 4;
    for y in 0..h {
        let row = y * stride;
        for x in 0..w {
            let mut z = (x as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                .wrapping_add(seed);
            z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let o = row + x * 4;
            for c in 0..3usize {
                let bits = (z >> (c * 8 + 16)) & 0xFF;
                if bits < 77 {
                    let delta: i16 = if (bits & 1) == 0 { 1 } else { -1 };
                    frame[o + c] = (i16::from(frame[o + c]) + delta).clamp(0, 255) as u8;
                }
            }
        }
    }
}
