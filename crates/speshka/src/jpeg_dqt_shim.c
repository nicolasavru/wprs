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

/*
 * Thin libjpeg-turbo C shim for abbreviated perceptual-DQT JPEG tiles and
 * single-pass decoding.
 *
 * Why a C shim instead of tj3* or direct Rust FFI:
 * 1. libjpeg-turbo's tj3* API hardcodes ITU-T T.81 Annex K quantization tables,
 *    cannot emit or pre-seed abbreviated streams (omitting JFIF APP0, DQT, and
 *    static Annex K DHT markers), and parses headers twice across
 *    tj3DecompressHeader + tj3Decompress8.
 * 2. turbojpeg-sys only binds turbojpeg.h, not jpeglib.h (whose
 *    jpeg_compress_struct, jpeg_decompress_struct, jpeg_error_mgr, and
 *    jpeg_destination_mgr layouts vary with JPEG_LIB_VERSION and platform
 *    c_long). Compiling against the vendored <jpeglib.h> guarantees exact ABI
 *    layout without bindgen or brittle hand-written #[repr(C)] definitions.
 * 3. libjpeg's error_exit must never return: setjmp/longjmp across Rust frames
 *    is UB, and extern "C-unwind" + catch_unwind cannot catch errors under
 *    release panic = "abort".
 */

#include <limits.h>
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define WPRS_HAS_X86_AVX2_TARGET 1
#else
#define WPRS_HAS_X86_AVX2_TARGET 0
#endif

#ifndef JCS_EXTENSIONS
#error "libjpeg-turbo <jpeglib.h> with JCS_EXTENSIONS (JCS_EXT_BGRX/BGRA) is required"
#endif

#define WPRS_JPEG_STRIP_MAX_W 256u
#define WPRS_JPEG_QUANT_ZERO_BIAS 0
#define WPRS_JPEG_QUANT_TRELLIS_FAST 1

/* Static AC deadzone threshold (`0.59`, DC untouched) tuned at iso-wire Q91
 * vs standard rounding Q90. */
static const float kStaticAcZeroBias = 0.59f;

/* Zigzag scan index -> natural 8x8 row-major DCT index. */
static const uint8_t kZigzagToNatural[DCTSIZE2] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

/* ITU-T T.81 Clause K.3 standard 8-bit Huffman tables, matching libjpeg's
 * std_huff_tables() byte-for-byte. */
static const UINT8 kAnnexKDcBits[2][17] = {
    {0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0},
};
static const UINT8 kAnnexKDcVal[2][12] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
};
static const UINT8 kAnnexKAcBits[2][17] = {
    {0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d},
    {0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77},
};
static const UINT8 kAnnexKAcVal[2][162] = {
    {0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06,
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
     0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa},
    {0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41,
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
     0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa},
};

struct wprs_jpeg_error_mgr {
  struct jpeg_error_mgr pub;
  jmp_buf setjmp_buffer;
  char msg[JMSG_LENGTH_MAX];
};

struct wprs_jpeg_dest_mgr {
  struct jpeg_destination_mgr pub;
  uint8_t *buf;
  size_t cap;
  size_t written;
};

struct wprs_ac_bit_table {
  float cat_run_bits[11][DCTSIZE2];
  float eob_bits;
};

struct wprs_jpeg_compressor {
  struct jpeg_compress_struct cinfo;
  struct wprs_jpeg_error_mgr jerr;
  struct wprs_jpeg_dest_mgr dest;
  struct wprs_ac_bit_table ac_bt[2];
  /* Per-worker L1d-resident iMCU strip scratch (`32 KiB`, lazily allocated
   * with the compressor handle only on Hybrid sessions). */
  float y_strip[16u * WPRS_JPEG_STRIP_MAX_W];
  float cb_strip[8u * WPRS_JPEG_STRIP_MAX_W];
  float cr_strip[8u * WPRS_JPEG_STRIP_MAX_W];
};

struct wprs_jpeg_decompressor {
  struct jpeg_decompress_struct cinfo;
  struct wprs_jpeg_error_mgr jerr;
};

static void wprs_jpeg_error_exit(j_common_ptr cinfo) {
  struct wprs_jpeg_error_mgr *jerr = (struct wprs_jpeg_error_mgr *)cinfo->err;
  (*cinfo->err->format_message)(cinfo, jerr->msg);
  longjmp(jerr->setjmp_buffer, 1);
}

static void wprs_jpeg_output_message(j_common_ptr cinfo) { (void)cinfo; }

/* Treat libjpeg corrupt-data warnings (JWRN_JPEG_EOF, JWRN_HUFF_BAD_CODE,
 * JWRN_HIT_MARKER, JWRN_EXTRANEOUS_DATA, etc.) as hard decode errors on
 * untrusted wire streams instead of silently returning corrupt pixels. */
static void wprs_jpeg_decompress_emit_message(j_common_ptr cinfo,
                                              int msg_level) {
  if (msg_level < 0) {
    (*cinfo->err->error_exit)(cinfo);
  }
}

static void wprs_jpeg_init_destination(j_compress_ptr cinfo) {
  struct wprs_jpeg_dest_mgr *dest = (struct wprs_jpeg_dest_mgr *)cinfo->dest;
  dest->pub.next_output_byte = dest->buf;
  dest->pub.free_in_buffer = dest->cap;
  dest->written = 0;
}

static boolean wprs_jpeg_empty_output_buffer(j_compress_ptr cinfo) {
  static const char kOverflowMsg[] = "JPEG destination buffer overflow";
  struct wprs_jpeg_error_mgr *jerr = (struct wprs_jpeg_error_mgr *)cinfo->err;
  memcpy(jerr->msg, kOverflowMsg, sizeof(kOverflowMsg));
  longjmp(jerr->setjmp_buffer, 1);
  return FALSE;
}

static void wprs_jpeg_term_destination(j_compress_ptr cinfo) {
  struct wprs_jpeg_dest_mgr *dest = (struct wprs_jpeg_dest_mgr *)cinfo->dest;
  dest->written = dest->cap - dest->pub.free_in_buffer;
}

static void wprs_copy_err(char *err_buf, size_t err_cap, const char *src) {
  if (err_buf == NULL || err_cap == 0) {
    return;
  }
  size_t len = strlen(src);
  if (len >= err_cap) {
    len = err_cap - 1;
  }
  memcpy(err_buf, src, len);
  err_buf[len] = '\0';
}

static void wprs_seed_annex_k_huff_tables(JHUFF_TBL *dc_ptrs[NUM_HUFF_TBLS],
                                          JHUFF_TBL *ac_ptrs[NUM_HUFF_TBLS]) {
  for (int t = 0; t < 2; ++t) {
    memcpy(dc_ptrs[t]->bits, kAnnexKDcBits[t], sizeof(kAnnexKDcBits[t]));
    memcpy(dc_ptrs[t]->huffval, kAnnexKDcVal[t], sizeof(kAnnexKDcVal[t]));
    memset(dc_ptrs[t]->huffval + sizeof(kAnnexKDcVal[t]), 0,
           sizeof(dc_ptrs[t]->huffval) - sizeof(kAnnexKDcVal[t]));
    dc_ptrs[t]->sent_table = FALSE;

    memcpy(ac_ptrs[t]->bits, kAnnexKAcBits[t], sizeof(kAnnexKAcBits[t]));
    memcpy(ac_ptrs[t]->huffval, kAnnexKAcVal[t], sizeof(kAnnexKAcVal[t]));
    memset(ac_ptrs[t]->huffval + sizeof(kAnnexKAcVal[t]), 0,
           sizeof(ac_ptrs[t]->huffval) - sizeof(kAnnexKAcVal[t]));
    ac_ptrs[t]->sent_table = FALSE;
  }
}

static inline float wprs_fabsf(float x) { return x < 0.0f ? -x : x; }

static inline float wprs_clamp_sample(float x) {
  if (x < -128.0f) {
    return -128.0f;
  }
  if (x > 127.0f) {
    return 127.0f;
  }
  return x;
}

static inline JCOEF wprs_round_clamp_coef(float x) {
  if (x >= 1023.0f) {
    return (JCOEF)1023;
  }
  if (x <= -1023.0f) {
    return (JCOEF)-1023;
  }
  return (JCOEF)(int)(x >= 0.0f ? (x + 0.5f) : (x - 0.5f));
}

static inline int wprs_ac_category(int mag) {
  if (mag <= 0) {
    return 0;
  }
  if (mag > 1023) {
    mag = 1023;
  }
#if defined(__GNUC__) || defined(__clang__)
  return 32 - __builtin_clz((unsigned int)mag);
#else
  int cat = 0;
  while (mag > 0) {
    mag >>= 1;
    cat++;
  }
  return cat;
#endif
}

static void wprs_build_ac_bit_table(const UINT8 bits[17],
                                    const UINT8 val[162],
                                    struct wprs_ac_bit_table *tbl) {
  float ac_bits[256];
  for (int i = 0; i < 256; ++i) {
    ac_bits[i] = 16.0f;
  }
  int p = 0;
  for (int len = 1; len <= 16; ++len) {
    for (int k = 0; k < bits[len]; ++k) {
      ac_bits[val[p++]] = (float)len;
    }
  }
  tbl->eob_bits = ac_bits[0x00];
  float zrl = ac_bits[0xF0];
  for (int r = 0; r < DCTSIZE2; ++r) {
    int n_zrl = r >> 4;
    int rem = r & 15;
    tbl->cat_run_bits[0][r] = 0.0f;
    for (int cat = 1; cat <= 10; ++cat) {
      tbl->cat_run_bits[cat][r] =
          (float)n_zrl * zrl + ac_bits[(rem << 4) | cat] + (float)cat;
    }
  }
}

/* 1-pass tropical (min, +) Viterbi trellis AC quantizer (`TrelFast`).
 * Uses Annex K AC bit-length LUT, prunes `|x| < 0.48`, tracks at most 8 active
 * predecessor states in a 64-bit shift register with barrier reset at
 * `d0 - d_near > 22 * lambda`, and clamps every output coefficient strictly to
 * `[-1023, +1023]`. */
static inline void wprs_quantize_block_trellis_fast(
    const float dct[DCTSIZE2], const float inv_q[DCTSIZE2],
    const float w_scale[DCTSIZE2], const struct wprs_ac_bit_table *bt,
    float lambda, JCOEF out[DCTSIZE2]) {
  memset(out, 0, DCTSIZE2 * sizeof(JCOEF));
  out[0] = wprs_round_clamp_coef(dct[0] * inv_q[0]);

  float x_arr[DCTSIZE2];
  int act_z[DCTSIZE2];
  int n_act = 0;
  for (int z = 1; z < DCTSIZE2; ++z) {
    int k = kZigzagToNatural[z];
    float x = dct[k] * inv_q[k];
    x_arr[z] = x;
    if (wprs_fabsf(x) >= 0.48f) {
      act_z[n_act++] = z;
    }
  }
  if (n_act == 0) {
    return;
  }

  float dp_adj[DCTSIZE2];
  int8_t prev_idx[DCTSIZE2];
  int16_t chosen_v[DCTSIZE2];
  uint64_t states_q = 0;
  int n_states = 1;
  dp_adj[0] = 0.0f;
  prev_idx[0] = -1;
  chosen_v[0] = 0;

  const float eob_cost = lambda * bt->eob_bits;
  const float barrier_thr = 22.0f * lambda;
  const float down_thr = 10.0f * lambda;
  float best_tot = eob_cost;
  int best_last = 0;

  for (int ai = 0; ai < n_act; ++ai) {
    int z = act_z[ai];
    int k = kZigzagToNatural[z];
    float x = x_arr[z];
    float ax = wprs_fabsf(x);
    float ws = w_scale[k];
    float d0 = ax * ax * ws;

    int sgn = (x < 0.0f) ? -1 : 1;
    int q_near = (ax >= 1023.0f) ? 1023 : (int)(ax + 0.5f);
    if (q_near < 1) {
      q_near = 1;
    }
    int c0 = wprs_ac_category(q_near);
    float e0 = ax - (float)q_near;
    float d_near = e0 * e0 * ws;

    const float *bits_c0 = bt->cat_run_bits[c0];
    float best_r0 = 1e30f;
    int best_p0 = 0;
    uint64_t st = states_q;
    for (int si = 0; si < n_states; ++si, st >>= 8) {
      int p = (int)(st & 0xFFu);
      float c = dp_adj[p] + lambda * bits_c0[z - p - 1];
      if (c < best_r0) {
        best_r0 = c;
        best_p0 = p;
      }
    }
    float best_cost = best_r0 + d_near;
    int best_p = best_p0;
    int best_v = sgn * q_near;

    if (c0 >= 2) {
      int v1 = (1 << (c0 - 1)) - 1;
      float e1 = ax - (float)v1;
      float d1 = e1 * e1 * ws;
      if (d1 - d_near < down_thr) {
        const float *bits_c1 = bt->cat_run_bits[c0 - 1];
        float best_r1 = 1e30f;
        int best_p1 = 0;
        st = states_q;
        for (int si = 0; si < n_states; ++si, st >>= 8) {
          int p = (int)(st & 0xFFu);
          float c = dp_adj[p] + lambda * bits_c1[z - p - 1];
          if (c < best_r1) {
            best_r1 = c;
            best_p1 = p;
          }
        }
        if (best_r1 + d1 < best_cost) {
          best_cost = best_r1 + d1;
          best_p = best_p1;
          best_v = sgn * v1;
        }
      }
    }

    float adj_z = best_cost - d0;
    dp_adj[z] = adj_z;
    prev_idx[z] = (int8_t)best_p;
    chosen_v[z] = (int16_t)best_v;
    float tot = adj_z + ((z < DCTSIZE2 - 1) ? eob_cost : 0.0f);
    if (tot < best_tot) {
      best_tot = tot;
      best_last = z;
    }

    if (d0 - d_near > barrier_thr) {
      states_q = (uint64_t)(uint8_t)z;
      n_states = 1;
      best_tot = tot;
      best_last = z;
    } else if (n_states < 8) {
      states_q |= ((uint64_t)(uint8_t)z) << (n_states * 8);
      n_states++;
    } else {
      states_q = (states_q >> 8) | (((uint64_t)(uint8_t)z) << 56);
    }
  }

  for (int cur = best_last; cur > 0; cur = prev_idx[cur]) {
    out[kZigzagToNatural[cur]] = (JCOEF)chosen_v[cur];
  }
}

static inline void wprs_bgrx_pixel_to_ycbcr(const uint8_t *px, float *y_out,
                                            float *cb_out, float *cr_out) {
  float b = (float)px[0];
  float g = (float)px[1];
  float r = (float)px[2];
  *y_out = wprs_clamp_sample(0.299f * r + 0.587f * g + 0.114f * b - 128.0f);
  *cb_out = wprs_clamp_sample(-0.168736f * r - 0.331264f * g + 0.5f * b);
  *cr_out = wprs_clamp_sample(0.5f * r - 0.418688f * g - 0.081312f * b);
}

#if !(WPRS_HAS_X86_AVX2_TARGET && defined(__AVX2__) && defined(__FMA__))
static void wprs_dct1d_8_scalar(const float in[8], float out[8]) {
  const float c1 = 0.9807852804032304f * 0.5f;
  const float s1 = 0.1950903220161283f * 0.5f;
  const float c2 = 0.9238795325112867f * 0.5f;
  const float s2 = 0.3826834323650898f * 0.5f;
  const float c3 = 0.8314696123025452f * 0.5f;
  const float s3 = 0.5555702330196022f * 0.5f;
  const float h = 0.7071067811865475f * 0.5f;

  float s07 = in[0] + in[7], d07 = in[0] - in[7];
  float s16 = in[1] + in[6], d16 = in[1] - in[6];
  float s25 = in[2] + in[5], d25 = in[2] - in[5];
  float s34 = in[3] + in[4], d34 = in[3] - in[4];

  float e03 = s07 + s34, e03d = s07 - s34;
  float e12 = s16 + s25, e12d = s16 - s25;

  out[0] = (e03 + e12) * h;
  out[4] = (e03 - e12) * h;
  out[2] = e03d * c2 + e12d * s2;
  out[6] = e03d * s2 - e12d * c2;
  out[1] = d07 * c1 + d16 * c3 + d25 * s3 + d34 * s1;
  out[3] = d07 * c3 - d16 * s1 - d25 * c1 - d34 * s3;
  out[5] = d07 * s3 - d16 * c1 + d25 * s1 + d34 * c3;
  out[7] = d07 * s1 - d16 * s3 + d25 * c3 - d34 * c1;
}

static void wprs_fdct_8x8_scalar(const float *src, uint32_t stride,
                                 float dst[DCTSIZE2]) {
  float tmp[DCTSIZE2];
  for (int r = 0; r < 8; ++r) {
    wprs_dct1d_8_scalar(src + (size_t)r * stride, tmp + r * 8);
  }
  for (int c = 0; c < 8; ++c) {
    float col_in[8], col_out[8];
    for (int r = 0; r < 8; ++r) {
      col_in[r] = tmp[r * 8 + c];
    }
    wprs_dct1d_8_scalar(col_in, col_out);
    for (int r = 0; r < 8; ++r) {
      dst[r * 8 + c] = col_out[r];
    }
  }
}

static void wprs_quantize_block_deadzone_scalar(const float dct[DCTSIZE2],
                                                const float inv_q[DCTSIZE2],
                                                float zb_ac,
                                                JCOEF out[DCTSIZE2]) {
  out[0] = wprs_round_clamp_coef(dct[0] * inv_q[0]);
  for (int k = 1; k < DCTSIZE2; ++k) {
    float qv = dct[k] * inv_q[k];
    out[k] = (wprs_fabsf(qv) >= zb_ac) ? wprs_round_clamp_coef(qv) : 0;
  }
}

static void wprs_bgrx_to_ycbcr_strip_scalar(const uint8_t *src_bgrx,
                                            uint32_t width, size_t pitch,
                                            uint32_t height, uint32_t y_base,
                                            uint32_t pw, int y_h_samp,
                                            int y_v_samp, float *y_strip,
                                            float *cb_strip, float *cr_strip) {
  uint32_t cpw = pw / (uint32_t)y_h_samp;
  if (y_h_samp == 1 && y_v_samp == 1) {
    for (uint32_t dy = 0; dy < 8u; ++dy) {
      uint32_t sy = (y_base + dy < height) ? (y_base + dy) : (height - 1u);
      const uint8_t *row = src_bgrx + (size_t)sy * pitch;
      float *yo = y_strip + (size_t)dy * pw;
      float *cbo = cb_strip + (size_t)dy * pw;
      float *cro = cr_strip + (size_t)dy * pw;
      for (uint32_t x = 0; x < width; ++x) {
        wprs_bgrx_pixel_to_ycbcr(row + (size_t)x * 4u, &yo[x], &cbo[x],
                                 &cro[x]);
      }
      float ly = yo[width - 1u], lcb = cbo[width - 1u], lcr = cro[width - 1u];
      for (uint32_t x = width; x < pw; ++x) {
        yo[x] = ly;
        cbo[x] = lcb;
        cro[x] = lcr;
      }
    }
  } else if (y_h_samp == 2 && y_v_samp == 1) {
    for (uint32_t dy = 0; dy < 8u; ++dy) {
      uint32_t sy = (y_base + dy < height) ? (y_base + dy) : (height - 1u);
      const uint8_t *row = src_bgrx + (size_t)sy * pitch;
      float *yo = y_strip + (size_t)dy * pw;
      float *cbo = cb_strip + (size_t)dy * cpw;
      float *cro = cr_strip + (size_t)dy * cpw;
      for (uint32_t cx = 0; cx < cpw; ++cx) {
        uint32_t x0 = cx * 2u, x1 = x0 + 1u;
        uint32_t sx0 = x0 < width ? x0 : width - 1u;
        uint32_t sx1 = x1 < width ? x1 : width - 1u;
        float y0, cb0, cr0, y1, cb1, cr1;
        wprs_bgrx_pixel_to_ycbcr(row + (size_t)sx0 * 4u, &y0, &cb0, &cr0);
        wprs_bgrx_pixel_to_ycbcr(row + (size_t)sx1 * 4u, &y1, &cb1, &cr1);
        yo[x0] = y0;
        yo[x1] = y1;
        cbo[cx] = 0.5f * (cb0 + cb1);
        cro[cx] = 0.5f * (cr0 + cr1);
      }
    }
  } else {
    for (uint32_t cdy = 0; cdy < 8u; ++cdy) {
      uint32_t sy0 =
          (y_base + cdy * 2u < height) ? (y_base + cdy * 2u) : (height - 1u);
      uint32_t sy1 = (y_base + cdy * 2u + 1u < height)
                         ? (y_base + cdy * 2u + 1u)
                         : (height - 1u);
      const uint8_t *r0 = src_bgrx + (size_t)sy0 * pitch;
      const uint8_t *r1 = src_bgrx + (size_t)sy1 * pitch;
      float *yo0 = y_strip + (size_t)(cdy * 2u) * pw;
      float *yo1 = y_strip + (size_t)(cdy * 2u + 1u) * pw;
      float *cbo = cb_strip + (size_t)cdy * cpw;
      float *cro = cr_strip + (size_t)cdy * cpw;
      for (uint32_t cx = 0; cx < cpw; ++cx) {
        uint32_t x0 = cx * 2u, x1 = x0 + 1u;
        uint32_t sx0 = x0 < width ? x0 : width - 1u;
        uint32_t sx1 = x1 < width ? x1 : width - 1u;
        float y00, cb00, cr00, y01, cb01, cr01;
        float y10, cb10, cr10, y11, cb11, cr11;
        wprs_bgrx_pixel_to_ycbcr(r0 + (size_t)sx0 * 4u, &y00, &cb00, &cr00);
        wprs_bgrx_pixel_to_ycbcr(r0 + (size_t)sx1 * 4u, &y01, &cb01, &cr01);
        wprs_bgrx_pixel_to_ycbcr(r1 + (size_t)sx0 * 4u, &y10, &cb10, &cr10);
        wprs_bgrx_pixel_to_ycbcr(r1 + (size_t)sx1 * 4u, &y11, &cb11, &cr11);
        yo0[x0] = y00;
        yo0[x1] = y01;
        yo1[x0] = y10;
        yo1[x1] = y11;
        cbo[cx] = 0.25f * (cb00 + cb01 + cb10 + cb11);
        cro[cx] = 0.25f * (cr00 + cr01 + cr10 + cr11);
      }
    }
  }
}

static void wprs_fill_coef_arrays_scalar(
    struct wprs_jpeg_compressor *comp, const uint8_t *src_bgrx, uint32_t width,
    size_t pitch, uint32_t height, uint32_t pw, uint32_t y_bw, uint32_t y_bh,
    uint32_t c_bw, int y_h_samp, int y_v_samp, int use_trellis, float zb_ac,
    float lambda, const float inv_q[2][DCTSIZE2],
    const float w_scale[2][DCTSIZE2], jvirt_barray_ptr coef_arrays[3]) {
  const uint32_t cpw = pw / (uint32_t)y_h_samp;
  float dct[DCTSIZE2];
  for (uint32_t by = 0; by < y_bh; by += (uint32_t)y_v_samp) {
    wprs_bgrx_to_ycbcr_strip_scalar(src_bgrx, width, pitch, height, by * 8u, pw,
                                    y_h_samp, y_v_samp, comp->y_strip,
                                    comp->cb_strip, comp->cr_strip);
    JBLOCKARRAY rows_y = (*comp->cinfo.mem->access_virt_barray)(
        (j_common_ptr)&comp->cinfo, coef_arrays[0], (JDIMENSION)by,
        (JDIMENSION)y_v_samp, TRUE);
    for (uint32_t vy = 0; vy < (uint32_t)y_v_samp; ++vy) {
      for (uint32_t bx = 0; bx < y_bw; ++bx) {
        wprs_fdct_8x8_scalar(comp->y_strip + (size_t)(vy * 8u) * pw + bx * 8u,
                             pw, dct);
        if (use_trellis) {
          wprs_quantize_block_trellis_fast(dct, inv_q[0], w_scale[0],
                                           &comp->ac_bt[0], lambda,
                                           rows_y[vy][bx]);
        } else {
          wprs_quantize_block_deadzone_scalar(dct, inv_q[0], zb_ac,
                                              rows_y[vy][bx]);
        }
      }
    }

    uint32_t cby = by / (uint32_t)y_v_samp;
    JBLOCKARRAY rows_cb = (*comp->cinfo.mem->access_virt_barray)(
        (j_common_ptr)&comp->cinfo, coef_arrays[1], (JDIMENSION)cby, 1, TRUE);
    JBLOCKARRAY rows_cr = (*comp->cinfo.mem->access_virt_barray)(
        (j_common_ptr)&comp->cinfo, coef_arrays[2], (JDIMENSION)cby, 1, TRUE);
    for (uint32_t bx = 0; bx < c_bw; ++bx) {
      wprs_fdct_8x8_scalar(comp->cb_strip + bx * 8u, cpw, dct);
      if (use_trellis) {
        wprs_quantize_block_trellis_fast(dct, inv_q[1], w_scale[1],
                                         &comp->ac_bt[1], lambda,
                                         rows_cb[0][bx]);
      } else {
        wprs_quantize_block_deadzone_scalar(dct, inv_q[1], zb_ac,
                                            rows_cb[0][bx]);
      }
      wprs_fdct_8x8_scalar(comp->cr_strip + bx * 8u, cpw, dct);
      if (use_trellis) {
        wprs_quantize_block_trellis_fast(dct, inv_q[1], w_scale[1],
                                         &comp->ac_bt[1], lambda,
                                         rows_cr[0][bx]);
      } else {
        wprs_quantize_block_deadzone_scalar(dct, inv_q[1], zb_ac,
                                            rows_cr[0][bx]);
      }
    }
  }
}
#endif

#if WPRS_HAS_X86_AVX2_TARGET
static int wprs_has_avx2(void) {
#if defined(__AVX2__)
  return 1;
#else
  return __builtin_cpu_supports("avx2");
#endif
}

static int wprs_has_avx2_fma(void) {
#if defined(__AVX2__) && defined(__FMA__)
  return 1;
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

__attribute__((target("avx2,fma"))) static inline void wprs_transpose_8x8_ps(
    __m256 *r0, __m256 *r1, __m256 *r2, __m256 *r3, __m256 *r4, __m256 *r5,
    __m256 *r6, __m256 *r7) {
  __m256 t0 = _mm256_unpacklo_ps(*r0, *r1), t1 = _mm256_unpackhi_ps(*r0, *r1);
  __m256 t2 = _mm256_unpacklo_ps(*r2, *r3), t3 = _mm256_unpackhi_ps(*r2, *r3);
  __m256 t4 = _mm256_unpacklo_ps(*r4, *r5), t5 = _mm256_unpackhi_ps(*r4, *r5);
  __m256 t6 = _mm256_unpacklo_ps(*r6, *r7), t7 = _mm256_unpackhi_ps(*r6, *r7);

  __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44),
         s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
  __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44),
         s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
  __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44),
         s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
  __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44),
         s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

  *r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
  *r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
  *r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
  *r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
  *r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
  *r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
  *r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
  *r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

__attribute__((target("avx2,fma"))) static inline void wprs_dct1d_8cols_avx2(
    __m256 *x0, __m256 *x1, __m256 *x2, __m256 *x3, __m256 *x4, __m256 *x5,
    __m256 *x6, __m256 *x7) {
  const __m256 vc1 = _mm256_set1_ps(0.9807852804032304f * 0.5f);
  const __m256 vs1 = _mm256_set1_ps(0.1950903220161283f * 0.5f);
  const __m256 vc2 = _mm256_set1_ps(0.9238795325112867f * 0.5f);
  const __m256 vs2 = _mm256_set1_ps(0.3826834323650898f * 0.5f);
  const __m256 vc3 = _mm256_set1_ps(0.8314696123025452f * 0.5f);
  const __m256 vs3 = _mm256_set1_ps(0.5555702330196022f * 0.5f);
  const __m256 vh = _mm256_set1_ps(0.7071067811865475f * 0.5f);

  __m256 s07 = _mm256_add_ps(*x0, *x7), d07 = _mm256_sub_ps(*x0, *x7);
  __m256 s16 = _mm256_add_ps(*x1, *x6), d16 = _mm256_sub_ps(*x1, *x6);
  __m256 s25 = _mm256_add_ps(*x2, *x5), d25 = _mm256_sub_ps(*x2, *x5);
  __m256 s34 = _mm256_add_ps(*x3, *x4), d34 = _mm256_sub_ps(*x3, *x4);

  __m256 e03 = _mm256_add_ps(s07, s34), e03d = _mm256_sub_ps(s07, s34);
  __m256 e12 = _mm256_add_ps(s16, s25), e12d = _mm256_sub_ps(s16, s25);

  *x0 = _mm256_mul_ps(_mm256_add_ps(e03, e12), vh);
  *x4 = _mm256_mul_ps(_mm256_sub_ps(e03, e12), vh);
  *x2 = _mm256_fmadd_ps(e03d, vc2, _mm256_mul_ps(e12d, vs2));
  *x6 = _mm256_fmsub_ps(e03d, vs2, _mm256_mul_ps(e12d, vc2));

  *x1 = _mm256_fmadd_ps(
      d07, vc1,
      _mm256_fmadd_ps(d16, vc3,
                      _mm256_fmadd_ps(d25, vs3, _mm256_mul_ps(d34, vs1))));
  *x3 = _mm256_fnmadd_ps(
      d34, vs3,
      _mm256_fnmadd_ps(d25, vc1,
                       _mm256_fmsub_ps(d07, vc3, _mm256_mul_ps(d16, vs1))));
  *x5 = _mm256_fmadd_ps(
      d34, vc3,
      _mm256_fmadd_ps(d25, vs1,
                      _mm256_fmsub_ps(d07, vs3, _mm256_mul_ps(d16, vc1))));
  *x7 = _mm256_fnmadd_ps(
      d34, vc1,
      _mm256_fmadd_ps(d25, vc3,
                      _mm256_fmsub_ps(d07, vs1, _mm256_mul_ps(d16, vs3))));
}

__attribute__((target("avx2,fma"))) static inline void wprs_fdct_8x8_to_buf_avx2(
    const float *src, uint32_t stride, float dst[DCTSIZE2]) {
  __m256 r0 = _mm256_loadu_ps(src + 0u * stride);
  __m256 r1 = _mm256_loadu_ps(src + 1u * stride);
  __m256 r2 = _mm256_loadu_ps(src + 2u * stride);
  __m256 r3 = _mm256_loadu_ps(src + 3u * stride);
  __m256 r4 = _mm256_loadu_ps(src + 4u * stride);
  __m256 r5 = _mm256_loadu_ps(src + 5u * stride);
  __m256 r6 = _mm256_loadu_ps(src + 6u * stride);
  __m256 r7 = _mm256_loadu_ps(src + 7u * stride);

  wprs_dct1d_8cols_avx2(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
  wprs_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
  wprs_dct1d_8cols_avx2(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
  wprs_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);

  _mm256_storeu_ps(dst + 0, r0);
  _mm256_storeu_ps(dst + 8, r1);
  _mm256_storeu_ps(dst + 16, r2);
  _mm256_storeu_ps(dst + 24, r3);
  _mm256_storeu_ps(dst + 32, r4);
  _mm256_storeu_ps(dst + 40, r5);
  _mm256_storeu_ps(dst + 48, r6);
  _mm256_storeu_ps(dst + 56, r7);
}

__attribute__((target("avx2,fma"))) static inline void wprs_fdct_quant_8x8_avx2(
    const float *src, uint32_t stride, const float inv_q[DCTSIZE2],
    const float thresh[DCTSIZE2], JCOEF dst[DCTSIZE2]) {
  __m256 r0 = _mm256_loadu_ps(src + 0u * stride);
  __m256 r1 = _mm256_loadu_ps(src + 1u * stride);
  __m256 r2 = _mm256_loadu_ps(src + 2u * stride);
  __m256 r3 = _mm256_loadu_ps(src + 3u * stride);
  __m256 r4 = _mm256_loadu_ps(src + 4u * stride);
  __m256 r5 = _mm256_loadu_ps(src + 5u * stride);
  __m256 r6 = _mm256_loadu_ps(src + 6u * stride);
  __m256 r7 = _mm256_loadu_ps(src + 7u * stride);

  wprs_dct1d_8cols_avx2(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
  wprs_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
  wprs_dct1d_8cols_avx2(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
  wprs_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);

  const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 c_neg1023 = _mm256_set1_ps(-1023.0f);
  const __m256 c_pos1023 = _mm256_set1_ps(1023.0f);
  __m256 rows[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
  for (int i = 0; i < 8; ++i) {
    __m256 qv = _mm256_mul_ps(rows[i], _mm256_loadu_ps(inv_q + i * 8));
    __m256 th = _mm256_loadu_ps(thresh + i * 8);
    __m256 m = _mm256_cmp_ps(_mm256_and_ps(qv, absmask), th, _CMP_GE_OQ);
    __m256 rv = _mm256_and_ps(
        m, _mm256_round_ps(qv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    rv = _mm256_max_ps(c_neg1023, _mm256_min_ps(c_pos1023, rv));
    __m256i iv = _mm256_cvtps_epi32(rv);
    __m128i lo = _mm256_castsi256_si128(iv);
    __m128i hi = _mm256_extracti128_si256(iv, 1);
    __m128i p16 = _mm_packs_epi32(lo, hi);
    _mm_storeu_si128((__m128i *)(dst + i * 8), p16);
  }
}

__attribute__((target("avx2,fma"))) static inline __m256 wprs_pair_sum_ps_avx2(
    __m256 a, __m256 b) {
  __m256 ev = _mm256_shuffle_ps(a, b, 0x88);
  __m256 od = _mm256_shuffle_ps(a, b, 0xDD);
  __m256 s = _mm256_add_ps(ev, od);
  return _mm256_castsi256_ps(
      _mm256_permute4x64_epi64(_mm256_castps_si256(s), 0xD8));
}

__attribute__((target("avx2,fma"))) static inline void wprs_bgrx8_to_rgb_y_avx2(
    const uint8_t *p, __m256 *fb_out, __m256 *fg_out, __m256 *fr_out,
    __m256 *fy_out) {
  const __m256 ky_r = _mm256_set1_ps(0.299f);
  const __m256 ky_g = _mm256_set1_ps(0.587f);
  const __m256 ky_b = _mm256_set1_ps(0.114f);
  const __m256 c_neg128 = _mm256_set1_ps(-128.0f);
  const __m256 c_pos127 = _mm256_set1_ps(127.0f);
  const __m256i mask8 = _mm256_set1_epi32(0xFF);

  __m256i px = _mm256_loadu_si256((const __m256i *)p);
  __m256 fb = _mm256_cvtepi32_ps(_mm256_and_si256(px, mask8));
  __m256 fg =
      _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 8), mask8));
  __m256 fr =
      _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 16), mask8));
  __m256 y = _mm256_fmadd_ps(
      fr, ky_r, _mm256_fmadd_ps(fg, ky_g, _mm256_fmadd_ps(fb, ky_b, c_neg128)));
  *fb_out = fb;
  *fg_out = fg;
  *fr_out = fr;
  *fy_out = _mm256_max_ps(c_neg128, _mm256_min_ps(c_pos127, y));
}

__attribute__((target("avx2,fma"))) static inline void wprs_bgrx8_to_ycbcr_avx2(
    const uint8_t *p, __m256 *fy, __m256 *fcb, __m256 *fcr) {
  const __m256 kcb_r = _mm256_set1_ps(-0.168736f);
  const __m256 kcb_g = _mm256_set1_ps(-0.331264f);
  const __m256 kcb_b = _mm256_set1_ps(0.5f);
  const __m256 kcr_r = _mm256_set1_ps(0.5f);
  const __m256 kcr_g = _mm256_set1_ps(-0.418688f);
  const __m256 kcr_b = _mm256_set1_ps(-0.081312f);
  const __m256 c_neg128 = _mm256_set1_ps(-128.0f);
  const __m256 c_pos127 = _mm256_set1_ps(127.0f);

  __m256 fb, fg, fr;
  wprs_bgrx8_to_rgb_y_avx2(p, &fb, &fg, &fr, fy);
  __m256 cb = _mm256_fmadd_ps(
      fr, kcb_r, _mm256_fmadd_ps(fg, kcb_g, _mm256_mul_ps(fb, kcb_b)));
  __m256 cr = _mm256_fmadd_ps(
      fr, kcr_r, _mm256_fmadd_ps(fg, kcr_g, _mm256_mul_ps(fb, kcr_b)));
  *fcb = _mm256_max_ps(c_neg128, _mm256_min_ps(c_pos127, cb));
  *fcr = _mm256_max_ps(c_neg128, _mm256_min_ps(c_pos127, cr));
}

__attribute__((target("avx2,fma"))) static inline void
wprs_bgrx_to_ycbcr_strip_avx2(const uint8_t *src_bgrx, uint32_t width,
                              size_t pitch, uint32_t height, uint32_t y_base,
                              uint32_t pw, int y_h_samp, int y_v_samp,
                              float *y_strip, float *cb_strip,
                              float *cr_strip) {
  const uint32_t cpw = pw / (uint32_t)y_h_samp;
  const __m256 c_neg128 = _mm256_set1_ps(-128.0f);
  const __m256 c_pos127 = _mm256_set1_ps(127.0f);

  if (y_h_samp == 1 && y_v_samp == 1) {
    for (uint32_t dy = 0; dy < 8u; ++dy) {
      uint32_t sy = (y_base + dy < height) ? (y_base + dy) : (height - 1u);
      const uint8_t *row = src_bgrx + (size_t)sy * pitch;
      float *yo = y_strip + (size_t)dy * pw;
      float *cbo = cb_strip + (size_t)dy * pw;
      float *cro = cr_strip + (size_t)dy * pw;
      uint32_t x = 0;
      for (; x + 8u <= width; x += 8u) {
        __m256 fy, fcb, fcr;
        wprs_bgrx8_to_ycbcr_avx2(row + (size_t)x * 4u, &fy, &fcb, &fcr);
        _mm256_storeu_ps(yo + x, fy);
        _mm256_storeu_ps(cbo + x, fcb);
        _mm256_storeu_ps(cro + x, fcr);
      }
      for (; x < width; ++x) {
        wprs_bgrx_pixel_to_ycbcr(row + (size_t)x * 4u, &yo[x], &cbo[x],
                                 &cro[x]);
      }
      float ly = yo[width - 1u], lcb = cbo[width - 1u], lcr = cro[width - 1u];
      for (; x < pw; ++x) {
        yo[x] = ly;
        cbo[x] = lcb;
        cro[x] = lcr;
      }
    }
  } else if (y_h_samp == 2 && y_v_samp == 1) {
    const __m256 kcb_r = _mm256_set1_ps(-0.168736f * 0.5f);
    const __m256 kcb_g = _mm256_set1_ps(-0.331264f * 0.5f);
    const __m256 kcb_b = _mm256_set1_ps(0.5f * 0.5f);
    const __m256 kcr_r = _mm256_set1_ps(0.5f * 0.5f);
    const __m256 kcr_g = _mm256_set1_ps(-0.418688f * 0.5f);
    const __m256 kcr_b = _mm256_set1_ps(-0.081312f * 0.5f);
    for (uint32_t dy = 0; dy < 8u; ++dy) {
      uint32_t sy = (y_base + dy < height) ? (y_base + dy) : (height - 1u);
      const uint8_t *row = src_bgrx + (size_t)sy * pitch;
      float *yo = y_strip + (size_t)dy * pw;
      float *cbo = cb_strip + (size_t)dy * cpw;
      float *cro = cr_strip + (size_t)dy * cpw;
      uint32_t x = 0;
      for (; x + 16u <= width; x += 16u) {
        __m256 fb0, fg0, fr0, y0, fb1, fg1, fr1, y1;
        wprs_bgrx8_to_rgb_y_avx2(row + (size_t)x * 4u, &fb0, &fg0, &fr0, &y0);
        wprs_bgrx8_to_rgb_y_avx2(row + (size_t)(x + 8u) * 4u, &fb1, &fg1, &fr1,
                                 &y1);
        _mm256_storeu_ps(yo + x, y0);
        _mm256_storeu_ps(yo + x + 8u, y1);
        __m256 bs = wprs_pair_sum_ps_avx2(fb0, fb1);
        __m256 gs = wprs_pair_sum_ps_avx2(fg0, fg1);
        __m256 rs = wprs_pair_sum_ps_avx2(fr0, fr1);
        __m256 cb = _mm256_fmadd_ps(
            rs, kcb_r, _mm256_fmadd_ps(gs, kcb_g, _mm256_mul_ps(bs, kcb_b)));
        __m256 cr = _mm256_fmadd_ps(
            rs, kcr_r, _mm256_fmadd_ps(gs, kcr_g, _mm256_mul_ps(bs, kcr_b)));
        _mm256_storeu_ps(cbo + (x >> 1),
                         _mm256_max_ps(c_neg128, _mm256_min_ps(c_pos127, cb)));
        _mm256_storeu_ps(cro + (x >> 1),
                         _mm256_max_ps(c_neg128, _mm256_min_ps(c_pos127, cr)));
      }
      for (uint32_t cx = x >> 1; cx < cpw; ++cx) {
        uint32_t x0 = cx * 2u, x1 = x0 + 1u;
        uint32_t sx0 = x0 < width ? x0 : width - 1u;
        uint32_t sx1 = x1 < width ? x1 : width - 1u;
        float y0, cb0, cr0, y1, cb1, cr1;
        wprs_bgrx_pixel_to_ycbcr(row + (size_t)sx0 * 4u, &y0, &cb0, &cr0);
        wprs_bgrx_pixel_to_ycbcr(row + (size_t)sx1 * 4u, &y1, &cb1, &cr1);
        yo[x0] = y0;
        yo[x1] = y1;
        cbo[cx] = 0.5f * (cb0 + cb1);
        cro[cx] = 0.5f * (cr0 + cr1);
      }
    }
  } else {
    const __m256 kcb_r = _mm256_set1_ps(-0.168736f * 0.25f);
    const __m256 kcb_g = _mm256_set1_ps(-0.331264f * 0.25f);
    const __m256 kcb_b = _mm256_set1_ps(0.5f * 0.25f);
    const __m256 kcr_r = _mm256_set1_ps(0.5f * 0.25f);
    const __m256 kcr_g = _mm256_set1_ps(-0.418688f * 0.25f);
    const __m256 kcr_b = _mm256_set1_ps(-0.081312f * 0.25f);
    for (uint32_t cdy = 0; cdy < 8u; ++cdy) {
      uint32_t sy0 =
          (y_base + cdy * 2u < height) ? (y_base + cdy * 2u) : (height - 1u);
      uint32_t sy1 = (y_base + cdy * 2u + 1u < height)
                         ? (y_base + cdy * 2u + 1u)
                         : (height - 1u);
      const uint8_t *r0 = src_bgrx + (size_t)sy0 * pitch;
      const uint8_t *r1 = src_bgrx + (size_t)sy1 * pitch;
      float *yo0 = y_strip + (size_t)(cdy * 2u) * pw;
      float *yo1 = y_strip + (size_t)(cdy * 2u + 1u) * pw;
      float *cbo = cb_strip + (size_t)cdy * cpw;
      float *cro = cr_strip + (size_t)cdy * cpw;
      uint32_t x = 0;
      for (; x + 16u <= width; x += 16u) {
        __m256 fb0a, fg0a, fr0a, y0a, fb1a, fg1a, fr1a, y1a;
        __m256 fb0b, fg0b, fr0b, y0b, fb1b, fg1b, fr1b, y1b;
        wprs_bgrx8_to_rgb_y_avx2(r0 + (size_t)x * 4u, &fb0a, &fg0a, &fr0a,
                                 &y0a);
        wprs_bgrx8_to_rgb_y_avx2(r1 + (size_t)x * 4u, &fb1a, &fg1a, &fr1a,
                                 &y1a);
        _mm256_storeu_ps(yo0 + x, y0a);
        _mm256_storeu_ps(yo1 + x, y1a);
        __m256 ba = _mm256_add_ps(fb0a, fb1a);
        __m256 ga = _mm256_add_ps(fg0a, fg1a);
        __m256 ra = _mm256_add_ps(fr0a, fr1a);

        wprs_bgrx8_to_rgb_y_avx2(r0 + (size_t)(x + 8u) * 4u, &fb0b, &fg0b,
                                 &fr0b, &y0b);
        wprs_bgrx8_to_rgb_y_avx2(r1 + (size_t)(x + 8u) * 4u, &fb1b, &fg1b,
                                 &fr1b, &y1b);
        _mm256_storeu_ps(yo0 + x + 8u, y0b);
        _mm256_storeu_ps(yo1 + x + 8u, y1b);
        __m256 bb = _mm256_add_ps(fb0b, fb1b);
        __m256 gb = _mm256_add_ps(fg0b, fg1b);
        __m256 rb = _mm256_add_ps(fr0b, fr1b);

        __m256 bs = wprs_pair_sum_ps_avx2(ba, bb);
        __m256 gs = wprs_pair_sum_ps_avx2(ga, gb);
        __m256 rs = wprs_pair_sum_ps_avx2(ra, rb);
        __m256 cb = _mm256_fmadd_ps(
            rs, kcb_r, _mm256_fmadd_ps(gs, kcb_g, _mm256_mul_ps(bs, kcb_b)));
        __m256 cr = _mm256_fmadd_ps(
            rs, kcr_r, _mm256_fmadd_ps(gs, kcr_g, _mm256_mul_ps(bs, kcr_b)));
        _mm256_storeu_ps(cbo + (x >> 1),
                         _mm256_max_ps(c_neg128, _mm256_min_ps(c_pos127, cb)));
        _mm256_storeu_ps(cro + (x >> 1),
                         _mm256_max_ps(c_neg128, _mm256_min_ps(c_pos127, cr)));
      }
      for (uint32_t cx = x >> 1; cx < cpw; ++cx) {
        uint32_t x0 = cx * 2u, x1 = x0 + 1u;
        uint32_t sx0 = x0 < width ? x0 : width - 1u;
        uint32_t sx1 = x1 < width ? x1 : width - 1u;
        float y00, cb00, cr00, y01, cb01, cr01;
        float y10, cb10, cr10, y11, cb11, cr11;
        wprs_bgrx_pixel_to_ycbcr(r0 + (size_t)sx0 * 4u, &y00, &cb00, &cr00);
        wprs_bgrx_pixel_to_ycbcr(r0 + (size_t)sx1 * 4u, &y01, &cb01, &cr01);
        wprs_bgrx_pixel_to_ycbcr(r1 + (size_t)sx0 * 4u, &y10, &cb10, &cr10);
        wprs_bgrx_pixel_to_ycbcr(r1 + (size_t)sx1 * 4u, &y11, &cb11, &cr11);
        yo0[x0] = y00;
        yo0[x1] = y01;
        yo1[x0] = y10;
        yo1[x1] = y11;
        cbo[cx] = 0.25f * (cb00 + cb01 + cb10 + cb11);
        cro[cx] = 0.25f * (cr00 + cr01 + cr10 + cr11);
      }
    }
  }
}

__attribute__((target("avx2,fma"))) static void wprs_fill_coef_arrays_avx2(
    struct wprs_jpeg_compressor *comp, const uint8_t *src_bgrx, uint32_t width,
    size_t pitch, uint32_t height, uint32_t pw, uint32_t y_bw, uint32_t y_bh,
    uint32_t c_bw, int y_h_samp, int y_v_samp, int use_trellis, float zb_ac,
    float lambda, const float inv_q[2][DCTSIZE2],
    const float w_scale[2][DCTSIZE2], jvirt_barray_ptr coef_arrays[3]) {
  const uint32_t cpw = pw / (uint32_t)y_h_samp;
  float thresh[DCTSIZE2];
  thresh[0] = 0.0f;
  for (int k = 1; k < DCTSIZE2; ++k) {
    thresh[k] = zb_ac;
  }
  float dct[DCTSIZE2];

  for (uint32_t by = 0; by < y_bh; by += (uint32_t)y_v_samp) {
    wprs_bgrx_to_ycbcr_strip_avx2(src_bgrx, width, pitch, height, by * 8u, pw,
                                  y_h_samp, y_v_samp, comp->y_strip,
                                  comp->cb_strip, comp->cr_strip);
    JBLOCKARRAY rows_y = (*comp->cinfo.mem->access_virt_barray)(
        (j_common_ptr)&comp->cinfo, coef_arrays[0], (JDIMENSION)by,
        (JDIMENSION)y_v_samp, TRUE);
    for (uint32_t vy = 0; vy < (uint32_t)y_v_samp; ++vy) {
      for (uint32_t bx = 0; bx < y_bw; ++bx) {
        const float *sp = comp->y_strip + (size_t)(vy * 8u) * pw + bx * 8u;
        if (use_trellis) {
          wprs_fdct_8x8_to_buf_avx2(sp, pw, dct);
          wprs_quantize_block_trellis_fast(dct, inv_q[0], w_scale[0],
                                           &comp->ac_bt[0], lambda,
                                           rows_y[vy][bx]);
        } else {
          wprs_fdct_quant_8x8_avx2(sp, pw, inv_q[0], thresh, rows_y[vy][bx]);
        }
      }
    }

    uint32_t cby = by / (uint32_t)y_v_samp;
    JBLOCKARRAY rows_cb = (*comp->cinfo.mem->access_virt_barray)(
        (j_common_ptr)&comp->cinfo, coef_arrays[1], (JDIMENSION)cby, 1, TRUE);
    JBLOCKARRAY rows_cr = (*comp->cinfo.mem->access_virt_barray)(
        (j_common_ptr)&comp->cinfo, coef_arrays[2], (JDIMENSION)cby, 1, TRUE);
    for (uint32_t bx = 0; bx < c_bw; ++bx) {
      if (use_trellis) {
        wprs_fdct_8x8_to_buf_avx2(comp->cb_strip + bx * 8u, cpw, dct);
        wprs_quantize_block_trellis_fast(dct, inv_q[1], w_scale[1],
                                         &comp->ac_bt[1], lambda,
                                         rows_cb[0][bx]);
        wprs_fdct_8x8_to_buf_avx2(comp->cr_strip + bx * 8u, cpw, dct);
        wprs_quantize_block_trellis_fast(dct, inv_q[1], w_scale[1],
                                         &comp->ac_bt[1], lambda,
                                         rows_cr[0][bx]);
      } else {
        wprs_fdct_quant_8x8_avx2(comp->cb_strip + bx * 8u, cpw, inv_q[1],
                                 thresh, rows_cb[0][bx]);
        wprs_fdct_quant_8x8_avx2(comp->cr_strip + bx * 8u, cpw, inv_q[1],
                                 thresh, rows_cr[0][bx]);
      }
    }
  }
}
/* Converts 16 YCbCr pixels held as 16-bit lanes in `y`, `cb_u16`, `cr_u16`
 * (each in `0..=255`) into two 32-byte BGRA (alpha = 0xFF) vectors using
 * libjpeg-turbo's exact `jdcolor-avx2.asm` / `jdcolext-avx2.asm` fixed-point
 * arithmetic. */
__attribute__((target("avx2"), always_inline)) static inline void
wprs_ycbcr16_to_bgra_avx2(__m256i y, __m256i cb_u16, __m256i cr_u16,
                          __m256i *out0, __m256i *out1) {
  const __m256i v_c128 = _mm256_set1_epi16(128);
  const __m256i v_one = _mm256_set1_epi16(1);
  const __m256i v_f0402 = _mm256_set1_epi16(26345);   /* FIX(1.40200) - 65536 */
  const __m256i v_mf0228 = _mm256_set1_epi16(-14942); /* FIX(1.77200) - 131072 */
  /* Interleaved `(-FIX(0.34414), 65536 - FIX(0.71414))` pairs for maddwd. */
  const __m256i v_mf0344_f0285 = _mm256_set1_epi32(
      (int)(((uint32_t)(uint16_t)18734u << 16) | (uint16_t)(-22554)));
  const __m256i v_half = _mm256_set1_epi32(1 << 15);
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_ff = _mm256_set1_epi8((char)0xFF);

  __m256i cb = _mm256_sub_epi16(cb_u16, v_c128);
  __m256i cr = _mm256_sub_epi16(cr_u16, v_c128);
  __m256i cb2 = _mm256_add_epi16(cb, cb);
  __m256i cr2 = _mm256_add_epi16(cr, cr);

  __m256i b_diff = _mm256_add_epi16(
      _mm256_srai_epi16(
          _mm256_add_epi16(_mm256_mulhi_epi16(cb2, v_mf0228), v_one), 1),
      cb2);
  __m256i r_diff = _mm256_add_epi16(
      _mm256_srai_epi16(
          _mm256_add_epi16(_mm256_mulhi_epi16(cr2, v_f0402), v_one), 1),
      cr);
  __m256i g_lo = _mm256_srai_epi32(
      _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(cb, cr),
                                         v_mf0344_f0285),
                       v_half),
      16);
  __m256i g_hi = _mm256_srai_epi32(
      _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(cb, cr),
                                         v_mf0344_f0285),
                       v_half),
      16);
  __m256i g_diff = _mm256_sub_epi16(_mm256_packs_epi32(g_lo, g_hi), cr);

  __m256i b8 = _mm256_packus_epi16(_mm256_add_epi16(y, b_diff), v_zero);
  __m256i g8 = _mm256_packus_epi16(_mm256_add_epi16(y, g_diff), v_zero);
  __m256i r8 = _mm256_packus_epi16(_mm256_add_epi16(y, r_diff), v_zero);

  __m256i bg = _mm256_unpacklo_epi8(b8, g8);
  __m256i ra = _mm256_unpacklo_epi8(r8, v_ff);
  __m256i bgra_lo = _mm256_unpacklo_epi16(bg, ra);
  __m256i bgra_hi = _mm256_unpackhi_epi16(bg, ra);
  *out0 = _mm256_permute2x128_si256(bgra_lo, bgra_hi, 0x20);
  *out1 = _mm256_permute2x128_si256(bgra_lo, bgra_hi, 0x31);
}

/* Stores `min(rem, 16)` BGRA pixels into `dst`, writing strictly
 * `[0 .. min(rem, 16) * 4)` bytes so sibling threads decoding disjoint columns
 * on the same row never race. When `stream != 0`, the caller must guarantee
 * `dst` is 64-byte aligned (so full 16-pixel stores cover one complete aligned
 * cache line without mixing WC/WB halves) and issue `_mm_sfence()` before
 * returning. */
__attribute__((target("avx2"), always_inline)) static inline void
wprs_emit_bgra16_avx2(uint8_t *dst, uint32_t rem, __m256i out0, __m256i out1,
                      int stream) {
  if (rem >= 16u) {
    if (stream) {
      _mm256_stream_si256((__m256i *)dst, out0);
      _mm256_stream_si256((__m256i *)(dst + 32u), out1);
    } else {
      _mm256_storeu_si256((__m256i *)dst, out0);
      _mm256_storeu_si256((__m256i *)(dst + 32u), out1);
    }
  } else {
    uint8_t tmp[64];
    _mm256_storeu_si256((__m256i *)tmp, out0);
    _mm256_storeu_si256((__m256i *)(tmp + 32u), out1);
    memcpy(dst, tmp, (size_t)rem * 4u);
  }
}

__attribute__((target("avx2"), always_inline)) static inline void
wprs_ycbcr444_to_bgra_avx2_mode(const uint8_t y_buf[8][WPRS_JPEG_STRIP_MAX_W],
                                const uint8_t cb_buf[8][WPRS_JPEG_STRIP_MAX_W],
                                const uint8_t cr_buf[8][WPRS_JPEG_STRIP_MAX_W],
                                uint32_t w, uint32_t n_rows, uint8_t *dst_bgrx,
                                size_t dst_pitch, int stream) {
  for (uint32_t r = 0; r < n_rows; ++r) {
    const uint8_t *yp = y_buf[r];
    const uint8_t *cbp = cb_buf[r];
    const uint8_t *crp = cr_buf[r];
    uint8_t *out = dst_bgrx + (size_t)r * dst_pitch;
    for (uint32_t x = 0; x < w; x += 16u) {
      __m256i y =
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(yp + x)));
      __m256i cb =
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(cbp + x)));
      __m256i cr =
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(crp + x)));
      __m256i out0;
      __m256i out1;
      wprs_ycbcr16_to_bgra_avx2(y, cb, cr, &out0, &out1);
      wprs_emit_bgra16_avx2(out + (size_t)x * 4u, w - x, out0, out1, stream);
    }
  }
}

/* Batched 8-row AVX2 YCbCr 4:4:4 -> BGRA conversion bypassing libjpeg's
 * per-row `sep_upsample` + `fullsize_upsample` + TLS-checked
 * `jsimd_ycc_rgb_convert` dispatch. Each plane must be readable for
 * `((w + 15) & ~15)` bytes per row; uses non-temporal `vmovntdq` stores when
 * `stream != 0` to match `jsimd_ycc_extbgrx_convert_avx2` without per-row
 * `sfence` overhead. */
__attribute__((target("avx2"))) static void wprs_ycbcr444_to_bgra_avx2(
    const uint8_t y_buf[8][WPRS_JPEG_STRIP_MAX_W],
    const uint8_t cb_buf[8][WPRS_JPEG_STRIP_MAX_W],
    const uint8_t cr_buf[8][WPRS_JPEG_STRIP_MAX_W], uint32_t w, uint32_t n_rows,
    uint8_t *dst_bgrx, size_t dst_pitch, int stream) {
  if (stream) {
    wprs_ycbcr444_to_bgra_avx2_mode(y_buf, cb_buf, cr_buf, w, n_rows, dst_bgrx,
                                    dst_pitch, 1);
  } else {
    wprs_ycbcr444_to_bgra_avx2_mode(y_buf, cb_buf, cr_buf, w, n_rows, dst_bgrx,
                                    dst_pitch, 0);
  }
}

__attribute__((target("avx2"), always_inline)) static inline __m256i
wprs_vert3_avx2(const uint8_t *cur, const uint8_t *adj) {
  __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)cur));
  __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)adj));
  return _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(c, c), c), a);
}

/* Register-only horizontal triangle (`h2v2_fancy_upsample`) filter matching
 * libjpeg-turbo's `jdsample.c`: given 16 vertical sums `vc = 3*cur + adj` plus
 * neighboring vectors `prev` (lane 15 = left neighbor) and `next` (lane 0 =
 * right neighbor), outputs 32 upsampled chroma values in `0..=255` as two
 * in-order 16-lane `int16_t` vectors `up_lo16` and `up_hi16` without touching
 * stack scratch memory (avoiding store-to-load forwarding stalls). */
__attribute__((target("avx2"), always_inline)) static inline void
wprs_horiz_fancy_avx2(__m256i prev, __m256i vc, __m256i next, __m256i *up_lo16,
                      __m256i *up_hi16) {
  const __m256i v_8 = _mm256_set1_epi16(8);
  const __m256i v_7 = _mm256_set1_epi16(7);
  __m256i vl =
      _mm256_alignr_epi8(vc, _mm256_permute2x128_si256(prev, vc, 0x21), 14);
  __m256i vr =
      _mm256_alignr_epi8(_mm256_permute2x128_si256(vc, next, 0x21), vc, 2);
  __m256i v3 = _mm256_add_epi16(_mm256_add_epi16(vc, vc), vc);
  __m256i ev =
      _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(v3, vl), v_8), 4);
  __m256i od =
      _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(v3, vr), v_7), 4);
  __m256i lo = _mm256_unpacklo_epi16(ev, od);
  __m256i hi = _mm256_unpackhi_epi16(ev, od);
  *up_lo16 = _mm256_permute2x128_si256(lo, hi, 0x20);
  *up_hi16 = _mm256_permute2x128_si256(lo, hi, 0x31);
}

__attribute__((target("avx2"), always_inline)) static inline void
wprs_ycbcr420_strip_to_bgra_avx2_mode(
    const uint8_t y_buf[16][WPRS_JPEG_STRIP_MAX_W],
    const uint8_t cb_buf[8][128], const uint8_t cr_buf[8][128],
    const uint8_t *prev_cb, const uint8_t *prev_cr, const uint8_t *next_cb,
    const uint8_t *next_cr, uint32_t w, uint32_t cw, uint32_t n_luma_rows,
    uint32_t valid_chroma_rows, uint8_t *dst_bgrx, size_t dst_pitch,
    int stream) {
  for (uint32_t r = 0; r < n_luma_rows; ++r) {
    const uint32_t cy = r >> 1;
    const uint8_t *cb_cur = cb_buf[cy];
    const uint8_t *cr_cur = cr_buf[cy];
    const uint8_t *cb_adj;
    const uint8_t *cr_adj;
    if ((r & 1u) == 0u) {
      cb_adj = (cy == 0u) ? prev_cb : cb_buf[cy - 1u];
      cr_adj = (cy == 0u) ? prev_cr : cr_buf[cy - 1u];
    } else if (cy + 1u < valid_chroma_rows) {
      cb_adj = cb_buf[cy + 1u];
      cr_adj = cr_buf[cy + 1u];
    } else if (next_cb != NULL) {
      cb_adj = next_cb;
      cr_adj = next_cr;
    } else {
      cb_adj = cb_cur;
      cr_adj = cr_cur;
    }
    const uint8_t *yp = y_buf[r];
    uint8_t *out = dst_bgrx + (size_t)r * dst_pitch;
    __m256i cb_prev =
        _mm256_set1_epi16((short)(3 * (int)cb_cur[0] + (int)cb_adj[0]));
    __m256i cr_prev =
        _mm256_set1_epi16((short)(3 * (int)cr_cur[0] + (int)cr_adj[0]));
    __m256i cb_v = wprs_vert3_avx2(cb_cur, cb_adj);
    __m256i cr_v = wprs_vert3_avx2(cr_cur, cr_adj);
    for (uint32_t i = 0; i < cw; i += 16u) {
      const int has_more = (i + 16u < cw);
      __m256i cb_next =
          has_more
              ? wprs_vert3_avx2(cb_cur + i + 16u, cb_adj + i + 16u)
              : _mm256_set1_epi16(
                    (short)(3 * (int)cb_cur[cw - 1u] + (int)cb_adj[cw - 1u]));
      __m256i cr_next =
          has_more
              ? wprs_vert3_avx2(cr_cur + i + 16u, cr_adj + i + 16u)
              : _mm256_set1_epi16(
                    (short)(3 * (int)cr_cur[cw - 1u] + (int)cr_adj[cw - 1u]));
      __m256i cb0;
      __m256i cb1;
      __m256i cr0;
      __m256i cr1;
      wprs_horiz_fancy_avx2(cb_prev, cb_v, cb_next, &cb0, &cb1);
      wprs_horiz_fancy_avx2(cr_prev, cr_v, cr_next, &cr0, &cr1);
      const uint32_t x = i * 2u;
      __m256i y0 =
          _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(yp + x)));
      __m256i b0;
      __m256i b1;
      wprs_ycbcr16_to_bgra_avx2(y0, cb0, cr0, &b0, &b1);
      wprs_emit_bgra16_avx2(out + (size_t)x * 4u, w - x, b0, b1, stream);
      if (x + 16u < w) {
        __m256i y1 = _mm256_cvtepu8_epi16(
            _mm_loadu_si128((const __m128i *)(yp + x + 16u)));
        wprs_ycbcr16_to_bgra_avx2(y1, cb1, cr1, &b0, &b1);
        wprs_emit_bgra16_avx2(out + (size_t)(x + 16u) * 4u, w - (x + 16u), b0,
                              b1, stream);
      }
      cb_prev = cb_v;
      cr_prev = cr_v;
      cb_v = cb_next;
      cr_v = cr_next;
    }
  }
}

/* Fused register-only 4:2:0 fancy-upsample + BGRA emit for one luma iMCU strip
 * (`y_buf[16]`, `cb_buf[8]`, `cr_buf[8]`) with clamped vertical neighbors
 * `prev_*` and `next_*`. `cw = (w + 1) / 2` must lie in `2..=128`; every
 * chroma row must be readable and initialized for `((cw + 15) & ~15)` bytes,
 * and when `(cw & 15) != 0` index `cw` must replicate index `cw - 1`. */
__attribute__((target("avx2"))) static void wprs_ycbcr420_strip_to_bgra_avx2(
    const uint8_t y_buf[16][WPRS_JPEG_STRIP_MAX_W],
    const uint8_t cb_buf[8][128], const uint8_t cr_buf[8][128],
    const uint8_t *prev_cb, const uint8_t *prev_cr, const uint8_t *next_cb,
    const uint8_t *next_cr, uint32_t w, uint32_t cw, uint32_t n_luma_rows,
    uint32_t valid_chroma_rows, uint8_t *dst_bgrx, size_t dst_pitch,
    int stream) {
  if (stream) {
    wprs_ycbcr420_strip_to_bgra_avx2_mode(
        y_buf, cb_buf, cr_buf, prev_cb, prev_cr, next_cb, next_cr, w, cw,
        n_luma_rows, valid_chroma_rows, dst_bgrx, dst_pitch, 1);
  } else {
    wprs_ycbcr420_strip_to_bgra_avx2_mode(
        y_buf, cb_buf, cr_buf, prev_cb, prev_cr, next_cb, next_cr, w, cw,
        n_luma_rows, valid_chroma_rows, dst_bgrx, dst_pitch, 0);
  }
}
#endif

struct wprs_jpeg_compressor *wprs_jpeg_compressor_new(void) {
  struct wprs_jpeg_compressor *volatile comp =
      (struct wprs_jpeg_compressor *)calloc(1, sizeof(*comp));
  if (comp == NULL) {
    return NULL;
  }
  comp->cinfo.err = jpeg_std_error(&comp->jerr.pub);
  comp->jerr.pub.error_exit = wprs_jpeg_error_exit;
  comp->jerr.pub.output_message = wprs_jpeg_output_message;
  if (setjmp(comp->jerr.setjmp_buffer) != 0) {
    jpeg_destroy_compress(&comp->cinfo);
    free(comp);
    return NULL;
  }
  jpeg_create_compress(&comp->cinfo);
  comp->dest.pub.init_destination = wprs_jpeg_init_destination;
  comp->dest.pub.empty_output_buffer = wprs_jpeg_empty_output_buffer;
  comp->dest.pub.term_destination = wprs_jpeg_term_destination;
  comp->cinfo.dest = &comp->dest.pub;
  wprs_build_ac_bit_table(kAnnexKAcBits[0], kAnnexKAcVal[0], &comp->ac_bt[0]);
  wprs_build_ac_bit_table(kAnnexKAcBits[1], kAnnexKAcVal[1], &comp->ac_bt[1]);
  return comp;
}

void wprs_jpeg_compressor_free(struct wprs_jpeg_compressor *comp) {
  if (comp == NULL) {
    return;
  }
  jpeg_destroy_compress(&comp->cinfo);
  free(comp);
}

int wprs_jpeg_compress_bgrx(struct wprs_jpeg_compressor *comp,
                            const uint8_t *src_bgrx, uint32_t width,
                            size_t pitch, uint32_t height, int y_h_samp,
                            int y_v_samp, int optimize_coding, int quant_mode,
                            const unsigned int y_table[DCTSIZE2],
                            const unsigned int c_table[DCTSIZE2],
                            uint8_t *dst_buf, size_t dst_cap, size_t *out_len,
                            char *err_buf, size_t err_cap) {
  if (comp == NULL || src_bgrx == NULL || width == 0 || height == 0 ||
      width > JPEG_MAX_DIMENSION || height > JPEG_MAX_DIMENSION ||
      pitch < (size_t)width * 4u || y_table == NULL || c_table == NULL ||
      dst_buf == NULL || dst_cap == 0 || out_len == NULL) {
    wprs_copy_err(err_buf, err_cap, "invalid JPEG compression arguments");
    return -1;
  }
  if (!((y_h_samp == 1 && y_v_samp == 1) || (y_h_samp == 2 && y_v_samp == 1) ||
        (y_h_samp == 2 && y_v_samp == 2))) {
    wprs_copy_err(err_buf, err_cap, "unsupported JPEG subsampling factors");
    return -1;
  }
  if (quant_mode != WPRS_JPEG_QUANT_ZERO_BIAS &&
      quant_mode != WPRS_JPEG_QUANT_TRELLIS_FAST) {
    wprs_copy_err(err_buf, err_cap, "unsupported JPEG quantization mode");
    return -1;
  }

  comp->jerr.msg[0] = '\0';
  if (setjmp(comp->jerr.setjmp_buffer) != 0) {
    jpeg_abort_compress(&comp->cinfo);
    comp->dest.buf = NULL;
    comp->dest.cap = 0;
    wprs_copy_err(err_buf, err_cap,
                  comp->jerr.msg[0] != '\0' ? comp->jerr.msg
                                            : "libjpeg compression error");
    return -1;
  }

  comp->dest.buf = dst_buf;
  comp->dest.cap = dst_cap;
  comp->dest.written = 0;

  /* Keep near-lossless Q100 (all quantizers == 1) on standard rounding. */
  int all_ones = 1;
  for (int k = 0; k < DCTSIZE2; ++k) {
    if (y_table[k] > 1u || c_table[k] > 1u) {
      all_ones = 0;
      break;
    }
  }
  const int use_trellis =
      (quant_mode == WPRS_JPEG_QUANT_TRELLIS_FAST && !all_ones);

#if WPRS_HAS_X86_AVX2_TARGET
  const int has_avx2 = wprs_has_avx2_fma();
#else
  const int has_avx2 = 0;
#endif
  /* Use the L1d strip coefficient path on tile widths `<= 256` whenever AVX2
   * is available or `TrelFast` is requested; fall back to `jpeg_write_scanlines`
   * on wider images or non-AVX2 LAN paths to preserve baseline SIMD speed. */
  const int use_coef_path =
      (width <= WPRS_JPEG_STRIP_MAX_W) && !all_ones && (has_avx2 || use_trellis);

  if (use_coef_path) {
    const uint32_t mcu_w = (uint32_t)y_h_samp * 8u;
    const uint32_t mcu_h = (uint32_t)y_v_samp * 8u;
    const uint32_t pw = ((width + mcu_w - 1u) / mcu_w) * mcu_w;
    const uint32_t ph = ((height + mcu_h - 1u) / mcu_h) * mcu_h;
    const uint32_t y_bw = pw / 8u;
    const uint32_t y_bh = ph / 8u;
    const uint32_t c_bw = y_bw / (uint32_t)y_h_samp;
    const uint32_t c_bh = y_bh / (uint32_t)y_v_samp;

    float inv_q[2][DCTSIZE2];
    float w_scale[2][DCTSIZE2];
    const int use_sse = (y_h_samp == 2 && y_v_samp == 2);
    float sum_y_q2 = 0.0f;
    for (int k = 0; k < DCTSIZE2; ++k) {
      float qy = (float)y_table[k];
      float qc = (float)c_table[k];
      inv_q[0][k] = 1.0f / qy;
      inv_q[1][k] = 1.0f / qc;
      w_scale[0][k] = use_sse ? (qy * qy * (1.0f / 64.0f)) : 1.0f;
      w_scale[1][k] = use_sse ? (qc * qc * (1.0f / 64.0f)) : 1.0f;
      sum_y_q2 += qy * qy;
    }
    const float lambda =
        use_sse ? (0.050f * (sum_y_q2 * (1.0f / (64.0f * 64.0f)))) : 0.06f;

    comp->cinfo.image_width = (JDIMENSION)width;
    comp->cinfo.image_height = (JDIMENSION)height;
    comp->cinfo.input_components = 3;
    comp->cinfo.in_color_space = JCS_RGB;
    jpeg_set_defaults(&comp->cinfo);
    jpeg_set_colorspace(&comp->cinfo, JCS_YCbCr);
    comp->cinfo.num_components = 3;
    comp->cinfo.optimize_coding = optimize_coding ? TRUE : FALSE;
    comp->cinfo.write_JFIF_header = FALSE;
    jpeg_add_quant_table(&comp->cinfo, 0, y_table, 100, TRUE);
    jpeg_add_quant_table(&comp->cinfo, 1, c_table, 100, TRUE);
    comp->cinfo.comp_info[0].quant_tbl_no = 0;
    comp->cinfo.comp_info[1].quant_tbl_no = 1;
    comp->cinfo.comp_info[2].quant_tbl_no = 1;
    comp->cinfo.comp_info[0].h_samp_factor = y_h_samp;
    comp->cinfo.comp_info[0].v_samp_factor = y_v_samp;
    comp->cinfo.comp_info[1].h_samp_factor = 1;
    comp->cinfo.comp_info[1].v_samp_factor = 1;
    comp->cinfo.comp_info[2].h_samp_factor = 1;
    comp->cinfo.comp_info[2].v_samp_factor = 1;

    jvirt_barray_ptr coef_arrays[3];
    coef_arrays[0] = (*comp->cinfo.mem->request_virt_barray)(
        (j_common_ptr)&comp->cinfo, JPOOL_IMAGE, FALSE, (JDIMENSION)y_bw,
        (JDIMENSION)y_bh, (JDIMENSION)y_v_samp);
    coef_arrays[1] = (*comp->cinfo.mem->request_virt_barray)(
        (j_common_ptr)&comp->cinfo, JPOOL_IMAGE, FALSE, (JDIMENSION)c_bw,
        (JDIMENSION)c_bh, 1);
    coef_arrays[2] = (*comp->cinfo.mem->request_virt_barray)(
        (j_common_ptr)&comp->cinfo, JPOOL_IMAGE, FALSE, (JDIMENSION)c_bw,
        (JDIMENSION)c_bh, 1);

    jpeg_write_coefficients(&comp->cinfo, coef_arrays);
    /* jpeg_write_coefficients() calls jpeg_suppress_tables(cinfo, FALSE)
     * unconditionally; suppress DQT (and static Annex K DHT when
     * !optimize_coding) immediately afterwards so jpeg_finish_compress()
     * emits abbreviated tiles. */
    if (optimize_coding) {
      comp->cinfo.quant_tbl_ptrs[0]->sent_table = TRUE;
      comp->cinfo.quant_tbl_ptrs[1]->sent_table = TRUE;
    } else {
      jpeg_suppress_tables(&comp->cinfo, TRUE);
    }

#if WPRS_HAS_X86_AVX2_TARGET && defined(__AVX2__) && defined(__FMA__)
    wprs_fill_coef_arrays_avx2(comp, src_bgrx, width, pitch, height, pw, y_bw,
                               y_bh, c_bw, y_h_samp, y_v_samp, use_trellis,
                               kStaticAcZeroBias, lambda, inv_q, w_scale,
                               coef_arrays);
#elif WPRS_HAS_X86_AVX2_TARGET
    if (has_avx2) {
      wprs_fill_coef_arrays_avx2(comp, src_bgrx, width, pitch, height, pw, y_bw,
                                 y_bh, c_bw, y_h_samp, y_v_samp, use_trellis,
                                 kStaticAcZeroBias, lambda, inv_q, w_scale,
                                 coef_arrays);
    } else {
      wprs_fill_coef_arrays_scalar(comp, src_bgrx, width, pitch, height, pw,
                                   y_bw, y_bh, c_bw, y_h_samp, y_v_samp,
                                   use_trellis, kStaticAcZeroBias, lambda,
                                   inv_q, w_scale, coef_arrays);
    }
#else
    wprs_fill_coef_arrays_scalar(comp, src_bgrx, width, pitch, height, pw, y_bw,
                                 y_bh, c_bw, y_h_samp, y_v_samp, use_trellis,
                                 kStaticAcZeroBias, lambda, inv_q, w_scale,
                                 coef_arrays);
#endif
    jpeg_finish_compress(&comp->cinfo);
    *out_len = comp->dest.written;
    comp->dest.buf = NULL;
    comp->dest.cap = 0;
    return 0;
  }

  comp->cinfo.image_width = (JDIMENSION)width;
  comp->cinfo.image_height = (JDIMENSION)height;
  comp->cinfo.input_components = 4;
  comp->cinfo.in_color_space = JCS_EXT_BGRX;

  jpeg_set_defaults(&comp->cinfo);
  comp->cinfo.dct_method = JDCT_ISLOW;
  comp->cinfo.optimize_coding = optimize_coding ? TRUE : FALSE;
  comp->cinfo.write_JFIF_header = FALSE;
  jpeg_add_quant_table(&comp->cinfo, 0, y_table, 100, TRUE);
  jpeg_add_quant_table(&comp->cinfo, 1, c_table, 100, TRUE);
  comp->cinfo.comp_info[0].quant_tbl_no = 0;
  comp->cinfo.comp_info[1].quant_tbl_no = 1;
  comp->cinfo.comp_info[2].quant_tbl_no = 1;
  comp->cinfo.comp_info[0].h_samp_factor = y_h_samp;
  comp->cinfo.comp_info[0].v_samp_factor = y_v_samp;
  comp->cinfo.comp_info[1].h_samp_factor = 1;
  comp->cinfo.comp_info[1].v_samp_factor = 1;
  comp->cinfo.comp_info[2].h_samp_factor = 1;
  comp->cinfo.comp_info[2].v_samp_factor = 1;

  /* Emit abbreviated tiles: always omit JFIF APP0 (-18 B) and deterministic
   * jpegli-YC135 DQT (-138 B); also omit static Annex K DHT (-432 B) when
   * !optimize_coding while keeping custom optimal DHT when optimize_coding.
   * Passing write_all_tables = FALSE to jpeg_start_compress preserves
   * sent_table flags instead of resetting them. */
  if (optimize_coding) {
    comp->cinfo.quant_tbl_ptrs[0]->sent_table = TRUE;
    comp->cinfo.quant_tbl_ptrs[1]->sent_table = TRUE;
  } else {
    jpeg_suppress_tables(&comp->cinfo, TRUE);
  }
  jpeg_start_compress(&comp->cinfo, FALSE);

  JSAMPROW rows[16];
  while (comp->cinfo.next_scanline < comp->cinfo.image_height) {
    JDIMENSION remaining = comp->cinfo.image_height - comp->cinfo.next_scanline;
    JDIMENSION batch = remaining < 16u ? remaining : 16u;
    const uint8_t *row_ptr =
        src_bgrx + (size_t)comp->cinfo.next_scanline * pitch;
    for (JDIMENSION i = 0; i < batch; ++i) {
      rows[i] = (JSAMPROW)(uintptr_t)(row_ptr + (size_t)i * pitch);
    }
    jpeg_write_scanlines(&comp->cinfo, rows, batch);
  }

  jpeg_finish_compress(&comp->cinfo);
  *out_len = comp->dest.written;
  comp->dest.buf = NULL;
  comp->dest.cap = 0;
  return 0;
}

struct wprs_jpeg_decompressor *wprs_jpeg_decompressor_new(void) {
  struct wprs_jpeg_decompressor *volatile decomp =
      (struct wprs_jpeg_decompressor *)calloc(1, sizeof(*decomp));
  if (decomp == NULL) {
    return NULL;
  }
  decomp->cinfo.err = jpeg_std_error(&decomp->jerr.pub);
  decomp->jerr.pub.error_exit = wprs_jpeg_error_exit;
  decomp->jerr.pub.output_message = wprs_jpeg_output_message;
  decomp->jerr.pub.emit_message = wprs_jpeg_decompress_emit_message;
  if (setjmp(decomp->jerr.setjmp_buffer) != 0) {
    jpeg_destroy_decompress(&decomp->cinfo);
    free(decomp);
    return NULL;
  }
  jpeg_create_decompress(&decomp->cinfo);
  /* Pre-allocate permanent table slots once so per-tile decode performs zero
   * JPOOL_PERMANENT allocations. */
  decomp->cinfo.quant_tbl_ptrs[0] =
      jpeg_alloc_quant_table((j_common_ptr)&decomp->cinfo);
  decomp->cinfo.quant_tbl_ptrs[1] =
      jpeg_alloc_quant_table((j_common_ptr)&decomp->cinfo);
  decomp->cinfo.dc_huff_tbl_ptrs[0] =
      jpeg_alloc_huff_table((j_common_ptr)&decomp->cinfo);
  decomp->cinfo.dc_huff_tbl_ptrs[1] =
      jpeg_alloc_huff_table((j_common_ptr)&decomp->cinfo);
  decomp->cinfo.ac_huff_tbl_ptrs[0] =
      jpeg_alloc_huff_table((j_common_ptr)&decomp->cinfo);
  decomp->cinfo.ac_huff_tbl_ptrs[1] =
      jpeg_alloc_huff_table((j_common_ptr)&decomp->cinfo);
  return decomp;
}

void wprs_jpeg_decompressor_free(struct wprs_jpeg_decompressor *decomp) {
  if (decomp == NULL) {
    return;
  }
  jpeg_destroy_decompress(&decomp->cinfo);
  free(decomp);
}

int wprs_jpeg_decompress_bgrx(struct wprs_jpeg_decompressor *decomp,
                              const uint8_t *src_jpeg, size_t src_len,
                              uint32_t expected_w, uint32_t expected_h,
                              const unsigned int y_table[DCTSIZE2],
                              const unsigned int c_table[DCTSIZE2],
                              uint8_t *dst_bgrx, size_t dst_pitch,
                              char *err_buf, size_t err_cap) {
  if (decomp == NULL || src_jpeg == NULL || src_len == 0 ||
      src_len > (size_t)ULONG_MAX || expected_w == 0 || expected_h == 0 ||
      expected_w > JPEG_MAX_DIMENSION || expected_h > JPEG_MAX_DIMENSION ||
      y_table == NULL || c_table == NULL || dst_bgrx == NULL ||
      dst_pitch < (size_t)expected_w * 4u) {
    wprs_copy_err(err_buf, err_cap, "invalid JPEG decompression arguments");
    return -1;
  }

  decomp->jerr.msg[0] = '\0';
  if (setjmp(decomp->jerr.setjmp_buffer) != 0) {
    jpeg_abort_decompress(&decomp->cinfo);
    wprs_copy_err(err_buf, err_cap,
                  decomp->jerr.msg[0] != '\0' ? decomp->jerr.msg
                                              : "libjpeg decompression error");
#if WPRS_HAS_X86_AVX2_TARGET
    _mm_sfence();
#endif
    return -1;
  }

  /* Pre-seed deterministic jpegli-YC135 DQT tables and static Annex K Huffman
   * tables unconditionally before jpeg_read_header so abbreviated tiles decode
   * cleanly even immediately after an optimize_coding tile (which carries
   * custom DHT markers that overwrite dc/ac_huff_tbl_ptrs[0..2]) or a prior
   * decode error. */
  for (int i = 0; i < DCTSIZE2; ++i) {
    decomp->cinfo.quant_tbl_ptrs[0]->quantval[i] = (UINT16)y_table[i];
    decomp->cinfo.quant_tbl_ptrs[1]->quantval[i] = (UINT16)c_table[i];
  }
  wprs_seed_annex_k_huff_tables(decomp->cinfo.dc_huff_tbl_ptrs,
                                decomp->cinfo.ac_huff_tbl_ptrs);

  jpeg_mem_src(&decomp->cinfo, src_jpeg, (unsigned long)src_len);
  jpeg_read_header(&decomp->cinfo, TRUE);

  if (decomp->cinfo.image_width != (JDIMENSION)expected_w ||
      decomp->cinfo.image_height != (JDIMENSION)expected_h) {
    char dim_msg[128];
    snprintf(dim_msg, sizeof(dim_msg),
             "JPEG dimensions %ux%u do not match tile rect %ux%u",
             (unsigned int)decomp->cinfo.image_width,
             (unsigned int)decomp->cinfo.image_height,
             (unsigned int)expected_w, (unsigned int)expected_h);
    jpeg_abort_decompress(&decomp->cinfo);
    wprs_copy_err(err_buf, err_cap, dim_msg);
    return -1;
  }
  /* Reject progressive, multi-scan, arithmetic-coded, non-8-bit, non-YCbCr,
   * and non-baseline scan-parameter (Ss/Se/Ah/Al) streams before
   * jpeg_start_decompress allocates scan buffers. Requiring
   * !progressive_mode && comps_in_scan == num_components guarantees libjpeg
   * sets has_multiple_scans = FALSE (strictly 1 scan max, preventing
   * progressive / multi-scan DoS bombs with zero full-image coefficient
   * virtual-array allocations). */
  if (decomp->cinfo.data_precision != 8 || decomp->cinfo.progressive_mode ||
      decomp->cinfo.arith_code || decomp->cinfo.num_components != 3 ||
      decomp->cinfo.comps_in_scan != 3 ||
      decomp->cinfo.jpeg_color_space != JCS_YCbCr || decomp->cinfo.Ss != 0 ||
      decomp->cinfo.Se != DCTSIZE2 - 1 || decomp->cinfo.Ah != 0 ||
      decomp->cinfo.Al != 0) {
    jpeg_abort_decompress(&decomp->cinfo);
    wprs_copy_err(
        err_buf, err_cap,
        "unsupported JPEG coding mode (expected 8-bit single-scan baseline YCbCr)");
    return -1;
  }
  for (int ci = 0; ci < 3; ++ci) {
    if ((unsigned int)decomp->cinfo.comp_info[ci].quant_tbl_no > 1u ||
        (unsigned int)decomp->cinfo.comp_info[ci].dc_tbl_no > 1u ||
        (unsigned int)decomp->cinfo.comp_info[ci].ac_tbl_no > 1u) {
      jpeg_abort_decompress(&decomp->cinfo);
      wprs_copy_err(err_buf, err_cap, "unsupported JPEG table index");
      return -1;
    }
  }
  const int y_h = decomp->cinfo.comp_info[0].h_samp_factor;
  const int y_v = decomp->cinfo.comp_info[0].v_samp_factor;
  const int y_samp_ok =
      (y_h == 1 && y_v == 1) || (y_h == 2 && y_v == 1) ||
      (y_h == 2 && y_v == 2);
  if (!y_samp_ok || decomp->cinfo.comp_info[1].h_samp_factor != 1 ||
      decomp->cinfo.comp_info[1].v_samp_factor != 1 ||
      decomp->cinfo.comp_info[2].h_samp_factor != 1 ||
      decomp->cinfo.comp_info[2].v_samp_factor != 1) {
    jpeg_abort_decompress(&decomp->cinfo);
    wprs_copy_err(
        err_buf, err_cap,
        "unsupported JPEG chroma subsampling (expected 4:4:4, 4:2:2, or 4:2:0)");
    return -1;
  }

#if WPRS_HAS_X86_AVX2_TARGET
  const int has_avx2 = wprs_has_avx2();
  const int use_raw_444 =
      (y_h == 1 && y_v == 1 && expected_w <= WPRS_JPEG_STRIP_MAX_W && has_avx2);
  /* libjpeg-turbo enables `h2v2_fancy_upsample` only when chroma
   * `downsampled_width > 2` (`expected_w >= 5`); narrower tiles use the
   * scanline fallback for exact parity. */
  const int use_raw_420 =
      (y_h == 2 && y_v == 2 && expected_w >= 5u &&
       expected_w <= WPRS_JPEG_STRIP_MAX_W && has_avx2);
#else
  const int use_raw_444 = 0;
  const int use_raw_420 = 0;
#endif
  const int use_raw = use_raw_444 || use_raw_420;
  decomp->cinfo.dct_method = JDCT_ISLOW;
  if (use_raw) {
    decomp->cinfo.raw_data_out = TRUE;
    decomp->cinfo.out_color_space = JCS_YCbCr;
    decomp->cinfo.do_fancy_upsampling = FALSE;
  } else {
    decomp->cinfo.raw_data_out = FALSE;
    decomp->cinfo.out_color_space = JCS_EXT_BGRA;
    decomp->cinfo.do_fancy_upsampling = TRUE;
  }

  jpeg_start_decompress(&decomp->cinfo);
  const int expected_comps = use_raw ? 3 : 4;
  if (decomp->cinfo.output_width != (JDIMENSION)expected_w ||
      decomp->cinfo.output_height != (JDIMENSION)expected_h ||
      decomp->cinfo.output_components != expected_comps) {
    jpeg_abort_decompress(&decomp->cinfo);
    wprs_copy_err(err_buf, err_cap, "unexpected JPEG output geometry");
    return -1;
  }

#if WPRS_HAS_X86_AVX2_TARGET
  /* Stream only full aligned 64-byte cache lines so a tile never shares a WC
   * and WB cache line with a sibling worker decoding an adjacent 8-px split. */
  const int stream =
      ((((uintptr_t)dst_bgrx | dst_pitch) & 63u) == 0u) && (expected_w >= 16u);
  if (use_raw_444) {
    uint8_t y_buf[8][WPRS_JPEG_STRIP_MAX_W];
    uint8_t cb_buf[8][WPRS_JPEG_STRIP_MAX_W];
    uint8_t cr_buf[8][WPRS_JPEG_STRIP_MAX_W];
    JSAMPROW y_rows[8];
    JSAMPROW cb_rows[8];
    JSAMPROW cr_rows[8];
    const uint32_t pad_w = (expected_w + 7u) & ~7u;
    const int need_tail_zero = ((pad_w & 15u) != 0u);
    for (int r = 0; r < 8; ++r) {
      y_rows[r] = y_buf[r];
      cb_rows[r] = cb_buf[r];
      cr_rows[r] = cr_buf[r];
      if (need_tail_zero) {
        memset(y_buf[r] + pad_w, 0, 8u);
        memset(cb_buf[r] + pad_w, 0, 8u);
        memset(cr_buf[r] + pad_w, 0, 8u);
      }
    }
    JSAMPARRAY planes[3] = {y_rows, cb_rows, cr_rows};
    while (decomp->cinfo.output_scanline < decomp->cinfo.output_height) {
      const uint32_t row = (uint32_t)decomp->cinfo.output_scanline;
      const JDIMENSION got = jpeg_read_raw_data(&decomp->cinfo, planes, 8u);
      if (got == 0u) {
        if (stream) {
          _mm_sfence();
        }
        jpeg_abort_decompress(&decomp->cinfo);
        wprs_copy_err(err_buf, err_cap, "libjpeg stalled reading scanlines");
        return -1;
      }
      const uint32_t remaining = expected_h - row;
      const uint32_t batch = remaining < (uint32_t)got ? remaining : (uint32_t)got;
      wprs_ycbcr444_to_bgra_avx2(y_buf, cb_buf, cr_buf, expected_w, batch,
                                 dst_bgrx + (size_t)row * dst_pitch, dst_pitch,
                                 stream);
    }
    if (stream) {
      _mm_sfence();
    }
    jpeg_finish_decompress(&decomp->cinfo);
    return 0;
  }
  if (use_raw_420) {
    const uint32_t cw = (expected_w + 1u) >> 1;
    const uint32_t ch = (expected_h + 1u) >> 1;
    if (decomp->cinfo.max_v_samp_factor != 2 ||
        decomp->cinfo.comp_info[1].downsampled_width != (JDIMENSION)cw ||
        decomp->cinfo.comp_info[1].downsampled_height != (JDIMENSION)ch ||
        decomp->cinfo.comp_info[2].downsampled_width != (JDIMENSION)cw ||
        decomp->cinfo.comp_info[2].downsampled_height != (JDIMENSION)ch) {
      jpeg_abort_decompress(&decomp->cinfo);
      wprs_copy_err(err_buf, err_cap, "unexpected 4:2:0 JPEG geometry");
      return -1;
    }
    uint8_t y_buf[2][16][WPRS_JPEG_STRIP_MAX_W];
    uint8_t cb_buf[2][8][128];
    uint8_t cr_buf[2][8][128];
    uint8_t prev_cb[128];
    uint8_t prev_cr[128];
    JSAMPROW y_rows[2][16];
    JSAMPROW cb_rows[2][8];
    JSAMPROW cr_rows[2][8];
    const uint32_t pad_cw8 = (cw + 7u) & ~7u;
    const uint32_t pad_cw16 = (cw + 15u) & ~15u;
    const int need_c_rep = ((cw & 15u) != 0u);
    const int need_c_tail = (pad_cw8 != pad_cw16);
    for (int s = 0; s < 2; ++s) {
      for (int r = 0; r < 16; ++r) {
        y_rows[s][r] = y_buf[s][r];
      }
      for (int r = 0; r < 8; ++r) {
        cb_rows[s][r] = cb_buf[s][r];
        cr_rows[s][r] = cr_buf[s][r];
        if (need_c_tail) {
          memset(cb_buf[s][r] + pad_cw8, 0, 8u);
          memset(cr_buf[s][r] + pad_cw8, 0, 8u);
        }
      }
    }
    JSAMPARRAY planes[2][3] = {
        {y_rows[0], cb_rows[0], cr_rows[0]},
        {y_rows[1], cb_rows[1], cr_rows[1]},
    };
    int cur_s = 0;
    if (jpeg_read_raw_data(&decomp->cinfo, planes[cur_s], 16u) != 16u) {
      jpeg_abort_decompress(&decomp->cinfo);
      wprs_copy_err(err_buf, err_cap, "libjpeg stalled reading scanlines");
      return -1;
    }
    if (need_c_rep) {
      for (int r = 0; r < 8; ++r) {
        cb_buf[cur_s][r][cw] = cb_buf[cur_s][r][cw - 1u];
        cr_buf[cur_s][r][cw] = cr_buf[cur_s][r][cw - 1u];
      }
    }
    for (uint32_t y0 = 0; y0 < expected_h; y0 += 16u) {
      const uint32_t remaining = expected_h - y0;
      const uint32_t n_luma = remaining < 16u ? remaining : 16u;
      const uint32_t valid_c = (n_luma + 1u) >> 1;
      const int has_next = (y0 + 16u < expected_h);
      const int next_s = cur_s ^ 1;
      if (has_next) {
        if (jpeg_read_raw_data(&decomp->cinfo, planes[next_s], 16u) != 16u) {
          if (stream) {
            _mm_sfence();
          }
          jpeg_abort_decompress(&decomp->cinfo);
          wprs_copy_err(err_buf, err_cap, "libjpeg stalled reading scanlines");
          return -1;
        }
        if (need_c_rep) {
          for (int r = 0; r < 8; ++r) {
            cb_buf[next_s][r][cw] = cb_buf[next_s][r][cw - 1u];
            cr_buf[next_s][r][cw] = cr_buf[next_s][r][cw - 1u];
          }
        }
      }
      const uint8_t *p_cb = (y0 == 0u) ? cb_buf[cur_s][0] : prev_cb;
      const uint8_t *p_cr = (y0 == 0u) ? cr_buf[cur_s][0] : prev_cr;
      const uint8_t *n_cb = has_next ? cb_buf[next_s][0] : NULL;
      const uint8_t *n_cr = has_next ? cr_buf[next_s][0] : NULL;
      wprs_ycbcr420_strip_to_bgra_avx2(
          y_buf[cur_s], cb_buf[cur_s], cr_buf[cur_s], p_cb, p_cr, n_cb, n_cr,
          expected_w, cw, n_luma, valid_c, dst_bgrx + (size_t)y0 * dst_pitch,
          dst_pitch, stream);
      if (has_next) {
        memcpy(prev_cb, cb_buf[cur_s][7], pad_cw16);
        memcpy(prev_cr, cr_buf[cur_s][7], pad_cw16);
        cur_s = next_s;
      }
    }
    if (stream) {
      _mm_sfence();
    }
    jpeg_finish_decompress(&decomp->cinfo);
    return 0;
  }
#endif

  JSAMPROW rows[16];
  while (decomp->cinfo.output_scanline < decomp->cinfo.output_height) {
    JDIMENSION remaining =
        decomp->cinfo.output_height - decomp->cinfo.output_scanline;
    JDIMENSION batch = remaining < 16u ? remaining : 16u;
    uint8_t *row_ptr =
        dst_bgrx + (size_t)decomp->cinfo.output_scanline * dst_pitch;
    for (JDIMENSION i = 0; i < batch; ++i) {
      rows[i] = (JSAMPROW)(row_ptr + (size_t)i * dst_pitch);
    }
    JDIMENSION got = jpeg_read_scanlines(&decomp->cinfo, rows, batch);
    if (got == 0) {
      jpeg_abort_decompress(&decomp->cinfo);
      wprs_copy_err(err_buf, err_cap, "libjpeg stalled reading scanlines");
      return -1;
    }
  }

  jpeg_finish_decompress(&decomp->cinfo);
  return 0;
}
