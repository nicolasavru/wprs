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
 * Thin SVT-AV1 4.x C shim for low-delay RTC CBR I420 encoding.
 *
 * Why a C shim instead of bindgen or hand-written Rust FFI:
 * 1. EbSvtAv1EncConfiguration carries architecture-sensitive padding and enum
 *    layouts that must match <EbSvtAv1Enc.h> verbatim without requiring
 *    libclang/bindgen at build time.
 * 2. Live ABR updates (RATE_CHANGE_EVENT) and packet buffer release stay
 *    scoped inside C so no SVT-AV1 output buffer can leak across FFI.
 */

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <EbSvtAv1Enc.h>

#define WPRS_SVT_MIN_DIM 64u
#define WPRS_SVT_MAX_WIDTH 16384u
#define WPRS_SVT_MAX_HEIGHT 8704u
#define WPRS_SVT_MAX_BITRATE_BPS 100000000u
#define WPRS_SVT_MIN_RTC_PRESET 9
#define WPRS_SVT_MAX_RTC_PRESET 13

struct wprs_svt_av1_encoder {
  EbComponentType *handle;
  uint32_t width;
  uint32_t height;
  uint32_t frame_bytes;
  uint32_t current_bitrate_bps;
  uint8_t *out_buf;
  size_t out_cap;
};

static void wprs_svt_copy_err(char *err_buf, size_t err_cap, const char *src) {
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

static void wprs_svt_noop_log_cb(void *context, SvtAv1LogLevel level,
                                 const char *tag, const char *fmt,
                                 va_list args) {
  (void)context;
  (void)level;
  (void)tag;
  (void)fmt;
  (void)args;
}

static void wprs_svt_format_err(char *err_buf, size_t err_cap,
                                const char *action, EbErrorType err) {
  char msg[160];
  snprintf(msg, sizeof(msg), "%s failed (EbErrorType=0x%08x)", action,
           (unsigned int)err);
  wprs_svt_copy_err(err_buf, err_cap, msg);
}

/* Caller must serialize calls to wprs_svt_av1_encoder_new and
 * wprs_svt_av1_encoder_free across threads because SVT-AV1 initializes global
 * CPU dispatch and logging state inside svt_av1_enc_init_handle. */
struct wprs_svt_av1_encoder *wprs_svt_av1_encoder_new(
    uint32_t width, uint32_t height, uint32_t fps_num, uint32_t fps_den,
    uint32_t target_bitrate_bps, int8_t preset, uint32_t level_of_parallelism,
    int full_range, char *err_buf, size_t err_cap) {
  if (width < WPRS_SVT_MIN_DIM || width > WPRS_SVT_MAX_WIDTH ||
      height < WPRS_SVT_MIN_DIM || height > WPRS_SVT_MAX_HEIGHT) {
    wprs_svt_copy_err(err_buf, err_cap, "SVT-AV1 dimensions out of range");
    return NULL;
  }
  if (fps_num == 0 || fps_den == 0) {
    wprs_svt_copy_err(err_buf, err_cap, "SVT-AV1 frame rate must be non-zero");
    return NULL;
  }
  if (target_bitrate_bps == 0 ||
      target_bitrate_bps > WPRS_SVT_MAX_BITRATE_BPS) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 target bitrate out of range (1..=100_000_000)");
    return NULL;
  }
  if (preset < WPRS_SVT_MIN_RTC_PRESET || preset > WPRS_SVT_MAX_RTC_PRESET) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 RTC preset must be in range 9..=13");
    return NULL;
  }
  if (level_of_parallelism < 1u || level_of_parallelism > 6u) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 level_of_parallelism must be in range 1..=6");
    return NULL;
  }

  static bool log_cb_installed = false;
  if (!log_cb_installed) {
    svt_av1_set_log_callback(wprs_svt_noop_log_cb, NULL);
    log_cb_installed = true;
  }

  struct wprs_svt_av1_encoder *enc =
      (struct wprs_svt_av1_encoder *)calloc(1, sizeof(*enc));
  if (enc == NULL) {
    wprs_svt_copy_err(err_buf, err_cap, "failed to allocate SVT-AV1 encoder");
    return NULL;
  }

  EbSvtAv1EncConfiguration cfg;
  memset(&cfg, 0, sizeof(cfg));
  EbErrorType err = svt_av1_enc_init_handle(&enc->handle, &cfg);
  if (err != EB_ErrorNone || enc->handle == NULL) {
    wprs_svt_format_err(err_buf, err_cap, "svt_av1_enc_init_handle", err);
    free(enc);
    return NULL;
  }

  cfg.rtc = true;
  cfg.enc_mode = preset;
  cfg.pred_structure = LOW_DELAY;
  cfg.hierarchical_levels = 0;
  cfg.look_ahead_distance = 0;
  cfg.enable_tf = 0;
  cfg.enable_tf_key = false;
  cfg.scene_change_detection = 0;
  cfg.intra_period_length = -1;
  cfg.intra_refresh_type = SVT_AV1_KF_REFRESH;
  cfg.rate_control_mode = SVT_AV1_RC_MODE_CBR;
  cfg.target_bit_rate = target_bitrate_bps;
  cfg.starting_buffer_level_ms = 500;
  cfg.optimal_buffer_level_ms = 600;
  cfg.maximum_buffer_size_ms = 700;
  cfg.under_shoot_pct = 50;
  cfg.over_shoot_pct = 50;
  cfg.source_width = width;
  cfg.source_height = height;
  cfg.frame_rate_numerator = fps_num;
  cfg.frame_rate_denominator = fps_den;
  cfg.encoder_bit_depth = EB_EIGHT_BIT;
  cfg.encoder_color_format = EB_YUV420;
  cfg.profile = MAIN_PROFILE;
  cfg.color_primaries = EB_CICP_CP_BT_709;
  cfg.transfer_characteristics = EB_CICP_TC_SRGB;
  cfg.matrix_coefficients = EB_CICP_MC_BT_709;
  cfg.color_range = full_range ? EB_CR_FULL_RANGE : EB_CR_STUDIO_RANGE;
  cfg.chroma_sample_position = EB_CSP_UNKNOWN;
  cfg.level_of_parallelism = level_of_parallelism;

  err = svt_av1_enc_set_parameter(enc->handle, &cfg);
  if (err != EB_ErrorNone) {
    wprs_svt_format_err(err_buf, err_cap, "svt_av1_enc_set_parameter", err);
    svt_av1_enc_deinit_handle(enc->handle);
    free(enc);
    return NULL;
  }

  err = svt_av1_enc_init(enc->handle);
  if (err != EB_ErrorNone) {
    wprs_svt_format_err(err_buf, err_cap, "svt_av1_enc_init", err);
    /* `svt_av1_enc_deinit` is the only path that frees `blk_geom_mds` and
     * signals partially initialized worker queues before handle teardown. */
    (void)svt_av1_enc_deinit(enc->handle);
    (void)svt_av1_enc_deinit_handle(enc->handle);
    free(enc);
    return NULL;
  }

  const uint64_t chroma_w = ((uint64_t)width + 1u) >> 1u;
  const uint64_t chroma_h = ((uint64_t)height + 1u) >> 1u;
  const uint64_t total_bytes =
      (uint64_t)width * (uint64_t)height + 2u * chroma_w * chroma_h;

  enc->width = width;
  enc->height = height;
  enc->frame_bytes = (uint32_t)total_bytes;
  enc->current_bitrate_bps = target_bitrate_bps;
  return enc;
}

int wprs_svt_av1_encode(struct wprs_svt_av1_encoder *enc, const uint8_t *y,
                        uint32_t y_stride, const uint8_t *u, uint32_t u_stride,
                        const uint8_t *v, uint32_t v_stride, int64_t pts,
                        int force_keyframe, uint32_t new_target_bitrate_bps,
                        const uint8_t **out_data, size_t *out_len,
                        int *out_is_keyframe, char *err_buf, size_t err_cap) {
  if (enc == NULL || enc->handle == NULL || y == NULL || u == NULL ||
      v == NULL || out_data == NULL || out_len == NULL ||
      out_is_keyframe == NULL) {
    wprs_svt_copy_err(err_buf, err_cap, "invalid SVT-AV1 encode arguments");
    return -1;
  }

  const uint32_t chroma_w = (enc->width + 1u) >> 1u;
  if (y_stride < enc->width || u_stride < chroma_w || v_stride < chroma_w) {
    wprs_svt_copy_err(err_buf, err_cap, "SVT-AV1 plane stride smaller than dim");
    return -1;
  }
  if (new_target_bitrate_bps > WPRS_SVT_MAX_BITRATE_BPS) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 dynamic bitrate exceeds 100_000_000 bps");
    return -1;
  }

  EbSvtIOFormat io;
  memset(&io, 0, sizeof(io));
  /* SVT-AV1 only reads from these plane pointers inside send_picture. */
  io.luma = (uint8_t *)(uintptr_t)y;
  io.cb = (uint8_t *)(uintptr_t)u;
  io.cr = (uint8_t *)(uintptr_t)v;
  io.y_stride = y_stride;
  io.cb_stride = u_stride;
  io.cr_stride = v_stride;

  EbBufferHeaderType hdr;
  memset(&hdr, 0, sizeof(hdr));
  hdr.size = sizeof(hdr);
  hdr.p_buffer = (uint8_t *)&io;
  hdr.n_filled_len = enc->frame_bytes;
  hdr.n_alloc_len = enc->frame_bytes;
  hdr.pts = pts;
  hdr.pic_type = force_keyframe ? EB_AV1_KEY_PICTURE : EB_AV1_INVALID_PICTURE;

  SvtAv1RateInfo rate_info;
  EbPrivDataNode rate_node;
  const bool update_rate = new_target_bitrate_bps != 0 &&
                           new_target_bitrate_bps != enc->current_bitrate_bps;
  if (update_rate) {
    rate_info.seq_qp = 0;
    rate_info.target_bit_rate = new_target_bitrate_bps;
    rate_node.node_type = RATE_CHANGE_EVENT;
    rate_node.data = &rate_info;
    rate_node.size = (uint32_t)sizeof(rate_info);
    rate_node.next = NULL;
    hdr.p_app_private = &rate_node;
  }

  EbErrorType err = svt_av1_enc_send_picture(enc->handle, &hdr);
  if (err != EB_ErrorNone) {
    wprs_svt_format_err(err_buf, err_cap, "svt_av1_enc_send_picture", err);
    return -1;
  }
  if (update_rate) {
    enc->current_bitrate_bps = new_target_bitrate_bps;
  }

  EbBufferHeaderType *pkt = NULL;
  err = svt_av1_enc_get_packet(enc->handle, &pkt, 0);
  if (err != EB_ErrorNone || pkt == NULL) {
    if (pkt != NULL) {
      svt_av1_enc_release_out_buffer(&pkt);
    }
    wprs_svt_format_err(err_buf, err_cap, "svt_av1_enc_get_packet", err);
    return -1;
  }

  if ((pkt->flags & EB_BUFFERFLAG_ERROR_MASK) != 0 || pkt->p_buffer == NULL ||
      pkt->n_filled_len == 0) {
    uint32_t flags = pkt->flags;
    svt_av1_enc_release_out_buffer(&pkt);
    char msg[128];
    snprintf(msg, sizeof(msg),
             "SVT-AV1 produced invalid packet (flags=0x%08x)", flags);
    wprs_svt_copy_err(err_buf, err_cap, msg);
    return -1;
  }

  const size_t len = (size_t)pkt->n_filled_len;
  if (len > enc->out_cap) {
    uint8_t *grown = (uint8_t *)realloc(enc->out_buf, len);
    if (grown == NULL) {
      svt_av1_enc_release_out_buffer(&pkt);
      wprs_svt_copy_err(err_buf, err_cap,
                        "failed to allocate SVT-AV1 packet output buffer");
      return -1;
    }
    enc->out_buf = grown;
    enc->out_cap = len;
  }

  memcpy(enc->out_buf, pkt->p_buffer, len);
  const int is_key = (pkt->pic_type == EB_AV1_KEY_PICTURE) ? 1 : 0;
  svt_av1_enc_release_out_buffer(&pkt);

  *out_data = enc->out_buf;
  *out_len = len;
  *out_is_keyframe = is_key;
  return 0;
}

void wprs_svt_av1_encoder_free(struct wprs_svt_av1_encoder *enc) {
  if (enc == NULL) {
    return;
  }
  if (enc->handle != NULL) {
    EbBufferHeaderType eos;
    memset(&eos, 0, sizeof(eos));
    eos.size = sizeof(eos);
    eos.flags = EB_BUFFERFLAG_EOS;
    (void)svt_av1_enc_send_picture(enc->handle, &eos);

    for (int i = 0; i < 64; ++i) {
      EbBufferHeaderType *pkt = NULL;
      EbErrorType err = svt_av1_enc_get_packet(enc->handle, &pkt, 1);
      const bool is_eos =
          (pkt != NULL && (pkt->flags & EB_BUFFERFLAG_EOS) != 0);
      if (pkt != NULL) {
        svt_av1_enc_release_out_buffer(&pkt);
      }
      if (err != EB_ErrorNone || is_eos) {
        break;
      }
    }

    /* If `svt_av1_enc_deinit` returns an error (e.g., `enc_drain_queue` failed
     * after an internal encoder error), SVT-AV1 returns before signaling
     * worker queues; calling `svt_av1_enc_deinit_handle` would deadlock
     * permanently in `pthread_join` while holding `SVT_AV1_LIFECYCLE_LOCK`. */
    if (svt_av1_enc_deinit(enc->handle) == EB_ErrorNone) {
      (void)svt_av1_enc_deinit_handle(enc->handle);
    }
  }
  free(enc->out_buf);
  free(enc);
}
