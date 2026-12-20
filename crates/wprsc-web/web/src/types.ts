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

export interface AuthStatusResponse {
  authenticated: boolean;
  auth_mode: "pam" | "token" | "worker" | "none" | string;
  username?: string;
}

export interface LoginOkResponse {
  authenticated: boolean;
  username: string;
}

export interface SessionStatusResponse {
  wprsd_connected: boolean;
  wayland_display?: string | null;
  desktop_active?: boolean;
  surface_count: number;
  audio_available?: boolean;
  wtPort?: number;
  wtCertHash?: string;
}

export interface AppTarget {
  id: string;
  name: string;
}

export interface TargetsResponse {
  targets: AppTarget[];
  desktop_environments: string[];
}

export interface LaunchResponse {
  launched: boolean;
  pid?: number;
  target_id: string;
}

export interface DesktopStartResponse {
  started: boolean;
  de?: string;
}

export interface ToplevelSummary {
  client_id: string;
  surface_id: string;
  title: string;
  app_id: string;
  active: boolean;
  maximized: boolean;
  fullscreen: boolean;
}

export interface CompositeLayer {
  client_id: string;
  surface_id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  buf_width: number;
  buf_height: number;
  opaque: boolean;
  alpha_multiplier: number;
  is_popup: boolean;
  u0: number;
  v0: number;
  u1: number;
  v1: number;
  transform: number;
  color_space?: "srgb" | "display-p3";
}

export interface DirtyRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type CursorAction =
  | { kind: "hidden" }
  | { kind: "named"; shape: string }
  | {
      kind: "surface";
      width: number;
      height: number;
      logical_width: number;
      logical_height: number;
      scale: number;
      hotspot_x: number;
      hotspot_y: number;
    };

export type VideoContentType = "none" | "photo" | "video" | "game";

export type ClientAction =
  | { type: "handshake_accepted"; server_version: string }
  | { type: "handshake_rejected"; status: string; server_version: string }
  | { type: "displaced" }
  | {
      type: "capabilities_updated";
      xwayland: boolean;
      av1_enabled: boolean;
      tile_cache_resumed: boolean;
    }
  | { type: "initial_sync_complete" }
  | { type: "toplevels_changed"; toplevels: ToplevelSummary[] }
  | { type: "composite_changed"; layers: CompositeLayer[] }
  | {
      type: "surface_frame_ready";
      client_id: string;
      surface_id: string;
      frame_seq: string;
      width: number;
      height: number;
      full_upload: boolean;
      dirty_rects: DirtyRect[];
      layers: CompositeLayer[];
    }
  | {
      type: "vram_frame_ready";
      client_id: string;
      surface_id: string;
      frame_seq: string;
      width: number;
      height: number;
      cmd_len: number;
      layers: CompositeLayer[];
    }
  | {
      type: "sync_worker_dicts";
      sync_id: string;
      batch_len: number;
    }
  | {
      type: "decode_tile_chunk";
      frame_id: string;
      chunk_id: number;
      client_id: string;
      surface_id: string;
      frame_seq: string;
      tile_count: number;
      batch_len: number;
    }
  | {
      type: "video_frame_ready";
      payload_id: string;
      client_id: string;
      surface_id: string;
      frame_seq: string;
      codec: string;
      color_space: "bt709_full" | "bt709_limited" | string;
      content_type: VideoContentType;
      capture_ts_us: string;
      buf_width: number;
      buf_height: number;
      dst_x: number;
      dst_y: number;
      dst_width: number;
      dst_height: number;
      encoded_width: number;
      encoded_height: number;
      is_keyframe: boolean;
      layers: CompositeLayer[];
    }
  | { type: "cursor_changed"; cursor: CursorAction }
  | { type: "clipboard_received"; mime_type: string; byte_len: number }
  | {
      type: "pointer_constraint_changed";
      locked: boolean;
      surface_id: string | null;
    }
  | {
      type: "text_input_changed";
      active: boolean;
      purpose: number;
      hint: number;
    }
  | { type: "heartbeat_ack"; seq: string; uplink_congested: boolean }
  | { type: "protocol_error"; message: string };

/** Externally-tagged low-frequency control inputs matching Rust `ClientInput`. */
export type ClientInput =
  | {
      viewport_resize: {
        width: number;
        height: number;
        scale_factor: number;
        physical_width: number;
        physical_height: number;
        refresh_rate_mhz: number;
      };
    }
  | { activate_toplevel: { client_id: string; surface_id: string } }
  | { close_toplevel: { client_id: string; surface_id: string } }
  | { pointer_lock_changed: { locked: boolean } }
  | { visibility_changed: { visible: boolean } }
  | { request_buffer_resync: { client_id: string; surface_id: string } }
  | { request_video_keyframe: { client_id: string; surface_id: string } }
  | { text_input_commit: { text: string } }
  | {
      text_input_preedit: {
        text: string | null;
        cursor_begin: number;
        cursor_end: number;
      };
    }
  | { set_keymap: { keymap: string } }
  | { vram_lost: { vram_l1_enabled: boolean; vram_wgsl_enabled: boolean } };

export interface WebClientConfig {
  viewport_width: number;
  viewport_height: number;
  physical_width: number;
  physical_height: number;
  scale_factor: number;
  refresh_rate_mhz: number;
  av1_supported: boolean;
  h264_supported?: boolean;
  h265_supported?: boolean;
  video_only?: boolean;
  tile_cache_l2_mib: number;
  tile_cache_l1_mib: number;
  parallel_workers: boolean;
  multi_lane?: boolean;
  vram_l1_enabled?: boolean;
  vram_wgsl_enabled?: boolean;
  display_p3_supported?: boolean;
}

export interface BrowserCapabilities {
  webgpu: boolean;
  webcodecsAv1: boolean;
  av1MaxLevel: string | null;
  webcodecsH264: boolean;
  h264MaxLevel: string | null;
  webcodecsH265: boolean;
  h265MaxLevel: string | null;
  webcodecsOpus: boolean;
  displayP3: boolean;
  sharedArrayBuffer: boolean;
  workerCount: number;
  refreshRateMhz: number;
  warnings: string[];
}

export function surfaceKeyStr(clientId: string, surfaceId: string): string {
  return `${clientId}:${surfaceId}`;
}

export function splitU64(idStr: string): [number, number] {
  const v = BigInt(idStr);
  const lo = Number(v & 0xffffffffn) >>> 0;
  const hi = Number((v >> 32n) & 0xffffffffn) >>> 0;
  return [lo, hi];
}
