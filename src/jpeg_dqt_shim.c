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

#ifndef JCS_EXTENSIONS
#error "libjpeg-turbo <jpeglib.h> with JCS_EXTENSIONS (JCS_EXT_BGRX/BGRA) is required"
#endif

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

struct wprs_jpeg_compressor {
  struct jpeg_compress_struct cinfo;
  struct wprs_jpeg_error_mgr jerr;
  struct wprs_jpeg_dest_mgr dest;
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
                            int y_v_samp, int optimize_coding,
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

  decomp->cinfo.out_color_space = JCS_EXT_BGRA;
  decomp->cinfo.dct_method = JDCT_ISLOW;
  decomp->cinfo.do_fancy_upsampling = TRUE;

  jpeg_start_decompress(&decomp->cinfo);
  if (decomp->cinfo.output_width != (JDIMENSION)expected_w ||
      decomp->cinfo.output_height != (JDIMENSION)expected_h ||
      decomp->cinfo.output_components != 4) {
    jpeg_abort_decompress(&decomp->cinfo);
    wprs_copy_err(err_buf, err_cap, "unexpected JPEG output geometry");
    return -1;
  }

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
