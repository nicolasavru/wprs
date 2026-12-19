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
use std::io::BufWriter;
use std::io::Write;
use std::path::Path;

use criterion::Throughput;
use criterion::measurement::Measurement;
use criterion::measurement::ValueFormatter;
use wprs_protocol::serialization::wayland::BufferFormat;

struct CompressedBytesFormatter;

impl ValueFormatter for CompressedBytesFormatter {
    fn scale_values(&self, typical_value: f64, values: &mut [f64]) -> &'static str {
        const KIB: f64 = 1024.0;
        const MIB: f64 = 1024.0 * 1024.0;
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

        let (factor, unit) = if typical_value < KIB {
            (1.0, "B/f")
        } else if typical_value < MIB {
            (1.0 / KIB, "KiB/f")
        } else if typical_value < GIB {
            (1.0 / MIB, "MiB/f")
        } else {
            (1.0 / GIB, "GiB/f")
        };

        for val in values {
            *val *= factor;
        }
        unit
    }

    fn scale_throughputs(
        &self,
        _typical_value: f64,
        throughput: &Throughput,
        values: &mut [f64],
    ) -> &'static str {
        match *throughput {
            Throughput::Bytes(raw)
            | Throughput::BytesDecimal(raw)
            | Throughput::ElementsAndBytes {
                elements: _,
                bytes: raw,
            } => {
                let raw_f = raw as f64;
                for val in values {
                    *val = raw_f / (*val).max(1.0);
                }
                "x"
            },
            Throughput::Bits(bits) => {
                let raw_bytes = (bits as f64) / 8.0;
                for val in values {
                    *val = raw_bytes / (*val).max(1.0);
                }
                "x"
            },
            Throughput::Elements(elems) => {
                let elems_f = elems as f64;
                for val in values {
                    *val /= elems_f.max(1.0);
                }
                "B/elem"
            },
        }
    }

    fn scale_for_machines(&self, _values: &mut [f64]) -> &'static str {
        "B"
    }
}

/// Custom Criterion [`Measurement`] tracking serialized wire bytes per frame.
///
/// Lower values represent smaller wire payloads (improvements in Criterion
/// baseline diffs), and pairing with `Throughput::Bytes(raw_frame_bytes)` makes
/// Criterion natively display and diff compression ratios (`Nx`).
pub struct CompressedBytes;

impl Measurement for CompressedBytes {
    type Intermediate = ();
    type Value = f64;

    fn start(&self) -> Self::Intermediate {}

    fn end(&self, _intermediate: Self::Intermediate) -> Self::Value {
        1.0
    }

    fn add(&self, v1: &Self::Value, v2: &Self::Value) -> Self::Value {
        v1 + v2
    }

    fn zero(&self) -> Self::Value {
        0.0
    }

    fn to_f64(&self, value: &Self::Value) -> f64 {
        *value
    }

    fn formatter(&self) -> &dyn ValueFormatter {
        &CompressedBytesFormatter
    }
}

/// Verifies bit-exact pixel parity between packed `src` and strided `dst`.
pub fn assert_lossless_exact(
    src: &[u8],
    src_stride: usize,
    dst: &[u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    format: BufferFormat,
    label: &str,
) {
    let row_bytes = width * 4;
    assert!(src_stride >= row_bytes, "{label}: src_stride too small");
    assert!(dst_stride >= row_bytes, "{label}: dst_stride too small");
    assert!(src.len() >= height * src_stride, "{label}: src too short");
    assert!(dst.len() >= height * dst_stride, "{label}: dst too short");

    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &dst[y * dst_stride..y * dst_stride + row_bytes];
        match format {
            BufferFormat::Argb8888 => {
                assert_eq!(s_row, d_row, "{label}: ARGB8888 mismatch on row {y}");
            },
            BufferFormat::Xrgb8888 => {
                for (x, (sp, dp)) in s_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(d_row.as_chunks::<4>().0)
                    .enumerate()
                {
                    assert_eq!(
                        &sp[..3],
                        &dp[..3],
                        "{label}: XRGB8888 RGB mismatch at ({x}, {y})",
                    );
                }
            },
        }
    }
}

/// Verifies bit-exact alpha channel preservation on `Argb8888` Hybrid frames.
pub fn assert_alpha_exact(
    src: &[u8],
    src_stride: usize,
    dst: &[u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    label: &str,
) {
    let row_bytes = width * 4;
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &dst[y * dst_stride..y * dst_stride + row_bytes];
        for (x, (sp, dp)) in s_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(d_row.as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(
                sp[3], dp[3],
                "{label}: ARGB8888 alpha mismatch at ({x}, {y})"
            );
        }
    }
}

/// Computes RGB PSNR (dB) and 8x8 block BT.709 luma SSIM between `src` and
/// strided `dst`. Returns `(f64::INFINITY, 1.0)` when RGB channels are exact.
pub fn compute_psnr_ssim(
    src: &[u8],
    src_stride: usize,
    dst: &[u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) -> (f64, f64) {
    let row_bytes = width * 4;
    let mut sse: u64 = 0;
    for y in 0..height {
        let s_row = &src[y * src_stride..y * src_stride + row_bytes];
        let d_row = &dst[y * dst_stride..y * dst_stride + row_bytes];
        for (sp, dp) in s_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(d_row.as_chunks::<4>().0)
        {
            let db = i32::from(sp[0]) - i32::from(dp[0]);
            let dg = i32::from(sp[1]) - i32::from(dp[1]);
            let dr = i32::from(sp[2]) - i32::from(dp[2]);
            sse += (db * db + dg * dg + dr * dr) as u64;
        }
    }

    if sse == 0 {
        return (f64::INFINITY, 1.0);
    }

    let mse = (sse as f64) / ((width * height * 3) as f64);
    let psnr = 10.0 * ((255.0 * 255.0) / mse).log10();

    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    let blocks_x = width / 8;
    let blocks_y = height / 8;
    if blocks_x == 0 || blocks_y == 0 {
        return (psnr, 0.0);
    }

    let mut ssim_sum = 0.0f64;
    for by in 0..blocks_y {
        let y0 = by * 8;
        for bx in 0..blocks_x {
            let x0 = bx * 8;
            let mut sum_x = 0.0f64;
            let mut sum_y = 0.0f64;
            let mut sum_xx = 0.0f64;
            let mut sum_yy = 0.0f64;
            let mut sum_xy = 0.0f64;
            for dy in 0..8 {
                let s_off = (y0 + dy) * src_stride + x0 * 4;
                let d_off = (y0 + dy) * dst_stride + x0 * 4;
                for dx in 0..8 {
                    let so = s_off + dx * 4;
                    let doff = d_off + dx * 4;
                    let lx = 0.0722 * f64::from(src[so])
                        + 0.7152 * f64::from(src[so + 1])
                        + 0.2126 * f64::from(src[so + 2]);
                    let ly = 0.0722 * f64::from(dst[doff])
                        + 0.7152 * f64::from(dst[doff + 1])
                        + 0.2126 * f64::from(dst[doff + 2]);
                    sum_x += lx;
                    sum_y += ly;
                    sum_xx += lx * lx;
                    sum_yy += ly * ly;
                    sum_xy += lx * ly;
                }
            }
            let n = 64.0;
            let mu_x = sum_x / n;
            let mu_y = sum_y / n;
            let var_x = (sum_xx / n - mu_x * mu_x).max(0.0);
            let var_y = (sum_yy / n - mu_y * mu_y).max(0.0);
            let cov_xy = sum_xy / n - mu_x * mu_y;
            let num = (2.0 * mu_x * mu_y + C1) * (2.0 * cov_xy + C2);
            let den = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
            ssim_sum += num / den;
        }
    }

    let ssim = ssim_sum / ((blocks_x * blocks_y) as f64);
    (psnr, ssim)
}

/// One row of the optional TSV/CSV A/B summary output.
#[derive(Debug, Clone)]
pub struct SummaryRow {
    pub workload: String,
    pub frames: usize,
    pub enc_ms_per_frame: f64,
    pub dec_ms_per_frame: f64,
    pub wire_bytes_per_frame: f64,
    pub raw_bytes_per_frame: u64,
    pub psnr_db: f64,
    pub ssim: f64,
}

fn format_field(value: &str, sep: char) -> String {
    if sep == ',' && (value.contains(',') || value.contains('"') || value.contains('\n')) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

/// Writes per-frame benchmark metrics in TSV (`'\t'`) or CSV (`','`) format.
pub fn write_summary_file(path: &Path, rows: &[SummaryRow], sep: char) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).unwrap_or_else(|err| {
            panic!(
                "Failed to create parent directory {}: {err}",
                parent.display()
            )
        });
    }

    let file = File::create(path)
        .unwrap_or_else(|err| panic!("Failed to create summary file {}: {err}", path.display()));
    let mut out = BufWriter::new(file);
    writeln!(
        out,
        "workload{sep}frames{sep}enc_ms_per_frame{sep}dec_ms_per_frame{sep}\
         wire_bytes_per_frame{sep}raw_bytes_per_frame{sep}compression_ratio{sep}psnr_db{sep}ssim",
    )
    .unwrap();

    for row in rows {
        let ratio = (row.raw_bytes_per_frame as f64) / row.wire_bytes_per_frame.max(1.0);
        let psnr_str = if row.psnr_db.is_infinite() {
            "inf".to_owned()
        } else {
            format!("{:.2}", row.psnr_db)
        };
        let workload = format_field(&row.workload, sep);
        writeln!(
            out,
            "{workload}{sep}{}{sep}{:.3}{sep}{:.3}{sep}{:.1}{sep}{}{sep}{:.2}{sep}{psnr_str}{sep}{:.4}",
            row.frames,
            row.enc_ms_per_frame,
            row.dec_ms_per_frame,
            row.wire_bytes_per_frame,
            row.raw_bytes_per_frame,
            ratio,
            row.ssim,
        )
        .unwrap();
    }
    out.flush().unwrap();
}
