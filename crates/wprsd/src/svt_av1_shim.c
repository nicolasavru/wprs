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
 * 2. Live control events (RATE_CHANGE_EVENT, FRAME_RATE_CHANGE_EVENT,
 *    PRESET_CHANGE_EVENT) and packet buffer release stay scoped inside C so no
 *    SVT-AV1 output buffer can leak across FFI.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <EbSvtAv1Enc.h>

#if !defined(SVT_AV1_VERSION_MAJOR) || SVT_AV1_VERSION_MAJOR != 4
#error "wprs_svt_av1_shim requires SVT-AV1 4.x headers (SVT_AV1_VERSION_MAJOR == 4)"
#endif

#define WPRS_SVT_MIN_DIM 64u
#define WPRS_SVT_MAX_WIDTH 16384u
#define WPRS_SVT_MAX_HEIGHT 8704u
#define WPRS_SVT_MAX_BITRATE_BPS 100000000u
#define WPRS_SVT_MIN_RTC_PRESET 7
#define WPRS_SVT_MAX_RTC_PRESET 13
#define WPRS_SVT_MAX_TILE_COLUMNS 4
/* `EbSvtAv1Enc.h` documents `DISALLOW_RECODE = 0` without exporting the
 * enumerator from `Source/API/`. */
#define WPRS_SVT_DISALLOW_RECODE 0u
/* Tight interactive VBV (150 ms max, `starting == optimal < maximum`) so
 * SVT-AV1's inverted leaky bucket (`buffer_level = (max - starting) * bw`)
 * starts exactly at `optimal_buffer_level` (50 ms) with no initial overshoot. */
#define WPRS_SVT_VBV_STARTING_MS 100u
#define WPRS_SVT_VBV_OPTIMAL_MS 100u
#define WPRS_SVT_VBV_MAXIMUM_MS 150u
#define WPRS_SVT_UNDERSHOOT_PCT 25u
#define WPRS_SVT_OVERSHOOT_PCT 25u
/* `min_qp_allowed = 10` avoids overspending bits on easy frames/keyframes;
 * `max_qp_allowed = 63` preserves full AV1 QP headroom so CBR holds bitrate
 * on high-detail 4K scenes without rate-control overshoot. */
#define WPRS_SVT_MIN_QP 10u
#define WPRS_SVT_MAX_QP 63u

struct wprs_svt_av1_encoder {
  EbComponentType *handle;
  uint32_t width;
  uint32_t height;
  uint32_t frame_bytes;
  uint32_t current_bitrate_bps;
  uint32_t current_fps_num;
  uint32_t current_fps_den;
  int8_t initial_preset;
  int8_t current_preset;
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

static void wprs_svt_format_err(char *err_buf, size_t err_cap,
                                const char *action, EbErrorType err) {
  char msg[160];
  snprintf(msg, sizeof(msg), "%s failed (EbErrorType=0x%08x)", action,
           (unsigned int)err);
  wprs_svt_copy_err(err_buf, err_cap, msg);
}

/* Caller must serialize calls to wprs_svt_av1_encoder_new and
 * wprs_svt_av1_encoder_free across threads because SVT-AV1 initializes global
 * CPU dispatch state inside svt_av1_enc_init_handle. */
struct wprs_svt_av1_encoder *wprs_svt_av1_encoder_new(
    uint32_t width, uint32_t height, uint32_t fps_num, uint32_t fps_den,
    uint32_t target_bitrate_bps, int8_t preset, uint32_t level_of_parallelism,
    int32_t tile_columns, int full_range, char *err_buf, size_t err_cap) {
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
                      "SVT-AV1 RTC preset must be in range 7..=13");
    return NULL;
  }
  if (level_of_parallelism < 1u || level_of_parallelism > 6u) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 level_of_parallelism must be in range 1..=6");
    return NULL;
  }
  if (tile_columns < 0 || tile_columns > WPRS_SVT_MAX_TILE_COLUMNS) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 tile_columns must be in range 0..=4");
    return NULL;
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
  cfg.starting_buffer_level_ms = WPRS_SVT_VBV_STARTING_MS;
  cfg.optimal_buffer_level_ms = WPRS_SVT_VBV_OPTIMAL_MS;
  cfg.maximum_buffer_size_ms = WPRS_SVT_VBV_MAXIMUM_MS;
  cfg.under_shoot_pct = WPRS_SVT_UNDERSHOOT_PCT;
  cfg.over_shoot_pct = WPRS_SVT_OVERSHOOT_PCT;
  cfg.recode_loop = WPRS_SVT_DISALLOW_RECODE;
  cfg.min_qp_allowed = WPRS_SVT_MIN_QP;
  cfg.max_qp_allowed = WPRS_SVT_MAX_QP;
  cfg.tile_columns = tile_columns;
  cfg.tile_rows = 0;
  /* Enable auto screen-content detection on M7/M8 (SVT-AV1 maps `>= 2` to 3
   * for RTC presets `<= ENC_M8` and forces 0 for `>= ENC_M9`). */
  cfg.screen_content_mode = (preset <= 8) ? 2u : 0u;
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
  enc->current_fps_num = fps_num;
  enc->current_fps_den = fps_den;
  enc->initial_preset = preset;
  enc->current_preset = preset;
  return enc;
}

int wprs_svt_av1_encode(struct wprs_svt_av1_encoder *enc, const uint8_t *y,
                        uint32_t y_stride, const uint8_t *u, uint32_t u_stride,
                        const uint8_t *v, uint32_t v_stride, int64_t pts,
                        int force_keyframe, uint32_t new_target_bitrate_bps,
                        uint32_t new_fps_num, uint32_t new_fps_den,
                        int8_t new_preset, const uint8_t **out_data,
                        size_t *out_len, int *out_is_keyframe, char *err_buf,
                        size_t err_cap) {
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
  if ((new_fps_num == 0) != (new_fps_den == 0)) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 dynamic frame rate must be both zero or both non-zero");
    return -1;
  }
  if (new_preset != -1 &&
      (new_preset < enc->initial_preset || new_preset > WPRS_SVT_MAX_RTC_PRESET)) {
    wprs_svt_copy_err(err_buf, err_cap,
                      "SVT-AV1 dynamic preset must be in initial_preset..=13");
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

  /* `copy_private_data_list` in SVT-AV1 deep-copies RATE_CHANGE_EVENT,
   * FRAME_RATE_CHANGE_EVENT, and PRESET_CHANGE_EVENT inside send_picture, so
   * stack-allocated payloads are safe here. */
  EbPrivDataNode *head = NULL;
  EbPrivDataNode **tail = &head;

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
    *tail = &rate_node;
    tail = &rate_node.next;
  }

  SvtAv1FrameRateInfo fps_info;
  EbPrivDataNode fps_node;
  const bool update_fps =
      new_fps_num != 0 && (new_fps_num != enc->current_fps_num ||
                           new_fps_den != enc->current_fps_den);
  if (update_fps) {
    fps_info.frame_rate_numerator = new_fps_num;
    fps_info.frame_rate_denominator = new_fps_den;
    fps_node.node_type = FRAME_RATE_CHANGE_EVENT;
    fps_node.data = &fps_info;
    fps_node.size = (uint32_t)sizeof(fps_info);
    fps_node.next = NULL;
    *tail = &fps_node;
    tail = &fps_node.next;
  }

  SvtAv1PresetInfo preset_info;
  EbPrivDataNode preset_node;
  const bool update_preset =
      new_preset != -1 && new_preset != enc->current_preset;
  if (update_preset) {
    preset_info.enc_mode = new_preset;
    preset_node.node_type = PRESET_CHANGE_EVENT;
    preset_node.data = &preset_info;
    preset_node.size = (uint32_t)sizeof(preset_info);
    preset_node.next = NULL;
    *tail = &preset_node;
    tail = &preset_node.next;
  }

  hdr.p_app_private = head;

  EbErrorType err = svt_av1_enc_send_picture(enc->handle, &hdr);
  if (err != EB_ErrorNone) {
    wprs_svt_format_err(err_buf, err_cap, "svt_av1_enc_send_picture", err);
    return -1;
  }
  if (update_rate) {
    enc->current_bitrate_bps = new_target_bitrate_bps;
  }
  if (update_fps) {
    enc->current_fps_num = new_fps_num;
    enc->current_fps_den = new_fps_den;
  }
  if (update_preset) {
    enc->current_preset = new_preset;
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
