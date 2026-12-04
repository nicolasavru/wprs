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
 * Thin libjpeg-turbo C shim for custom perceptual JPEG quantization tables.
 *
 * Why a C shim instead of tj3* or direct Rust FFI:
 * 1. libjpeg-turbo's tj3* API hardcodes ITU-T T.81 Annex K quantization tables
 *    and exposes no custom-DQT API.
 * 2. turbojpeg-sys only binds turbojpeg.h, not jpeglib.h (whose
 *    jpeg_compress_struct, jpeg_error_mgr, and jpeg_destination_mgr layouts
 *    vary with JPEG_LIB_VERSION and platform c_long). Compiling against the
 *    vendored <jpeglib.h> guarantees exact ABI layout without bindgen or
 *    brittle hand-written #[repr(C)] definitions.
 * 3. libjpeg's error_exit must never return: setjmp/longjmp across Rust frames
 *    is UB, and extern "C-unwind" + catch_unwind cannot catch errors under
 *    release panic = "abort".
 */

#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>

#ifndef JCS_EXTENSIONS
#error "libjpeg-turbo <jpeglib.h> with JCS_EXTENSIONS (JCS_EXT_BGRX) is required"
#endif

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

static void wprs_jpeg_error_exit(j_common_ptr cinfo) {
  struct wprs_jpeg_error_mgr *jerr = (struct wprs_jpeg_error_mgr *)cinfo->err;
  (*cinfo->err->format_message)(cinfo, jerr->msg);
  longjmp(jerr->setjmp_buffer, 1);
}

static void wprs_jpeg_output_message(j_common_ptr cinfo) { (void)cinfo; }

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

  jpeg_start_compress(&comp->cinfo, TRUE);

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
