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

export type AuthMode = "pam" | "token" | "none" | "worker";

export interface AuthStatusResponse {
  authenticated: boolean;
  auth_mode: AuthMode;
  username: string | null;
}

export interface LoginOkResponse {
  authenticated: boolean;
  username: string;
}

export interface SessionStatusResponse {
  wprsd_reachable: boolean;
  connected: boolean;
  surface_count: number;
  wayland_display: string | null;
  desktop_service: string;
  desktop_active: boolean;
  auto_start_desktop: boolean;
}

export interface PublicAppTarget {
  id: string;
  name: string;
}

export interface TargetsResponse {
  desktop_environments: string[];
  apps: PublicAppTarget[];
}

export interface DesktopStartResponse {
  started: boolean;
  de: string | null;
}

export interface LaunchResponse {
  target_id: string;
  pid: number;
  wayland_display: string;
}

export interface WebClientConfig {
  force?: boolean;
  av1_supported: boolean;
  video_only?: boolean;
  tile_cache_l2_mib?: number;
  tile_cache_l1_mib?: number;
  parallel_workers: boolean;
  viewport_width: number;
  viewport_height: number;
  scale_factor: number;
}

export interface ActionCopyRect {
  src_x: number;
  src_y: number;
  dst_x: number;
  dst_y: number;
  w: number;
  h: number;
}

export interface ActionTileRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ToplevelSummary {
  client_id: string;
  surface_id: string;
  title: string;
  app_id: string;
  width: number;
  height: number;
  active: boolean;
  fullscreen: boolean;
  maximized: boolean;
}

export interface CompositeLayer {
  client_id: string;
  surface_id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  buffer_width: number;
  buffer_height: number;
  opaque: boolean;
  alpha: number;
  is_popup: boolean;
}

export type CursorAction =
  | { kind: "hidden" }
  | { kind: "named"; shape: string }
  | {
      kind: "surface";
      width: number;
      height: number;
      hotspot_x: number;
      hotspot_y: number;
    };

export type ClientAction =
  | { type: "handshake_accepted"; server_version: string }
  | {
      type: "handshake_rejected";
      status: string;
      server_version: string;
      client_version: string;
    }
  | {
      type: "capabilities";
      xwayland: boolean;
      tile_cache_resumed: boolean;
      supported_video_codecs: string[];
    }
  | { type: "initial_sync_complete"; toplevel_count: number }
  | { type: "displaced" }
  | { type: "heartbeat_ack"; seq: string }
  | {
      type: "scene_changed";
      toplevels: ToplevelSummary[];
      layers: CompositeLayer[];
    }
  | {
      type: "surface_frame_ready";
      client_id: string;
      surface_id: string;
      frame_seq: string;
      width: number;
      height: number;
      stride: number;
      opaque: boolean;
      incremental: boolean;
      copy_rects: ActionCopyRect[];
      dirty_rects: ActionTileRect[];
    }
  | { type: "surface_removed"; client_id: string; surface_id: string }
  | {
      type: "decode_tiles_parallel";
      job_id: string;
      tile_count: number;
      batch_len: number;
    }
  | {
      type: "video_frame_ready";
      payload_id: string;
      frame_seq: string;
      client_id: string;
      surface_id: string;
      width: number;
      height: number;
      dst_x: number;
      dst_y: number;
      dst_width: number;
      dst_height: number;
      encoded_width: number;
      encoded_height: number;
      is_keyframe: boolean;
      codec: string;
      color_space: string;
      payload_len: number;
    }
  | { type: "cursor_changed"; cursor: CursorAction }
  | { type: "clipboard_received"; mime_type: string; byte_len: number }
  | { type: "system_bell" };

export type ClientInput =
  | {
      type: "viewport_resize";
      width: number;
      height: number;
      scale_factor: number;
    }
  | { type: "activate_toplevel"; client_id: string; surface_id: string }
  | { type: "close_toplevel"; client_id: string; surface_id: string }
  | { type: "set_fullscreen"; fullscreen: boolean }
  | { type: "pointer_motion"; x: number; y: number }
  | { type: "pointer_leave" }
  | {
      type: "pointer_button";
      x: number;
      y: number;
      button: number;
      pressed: boolean;
    }
  | {
      type: "pointer_axis";
      x: number;
      y: number;
      dx: number;
      dy: number;
      v120_x: number;
      v120_y: number;
      discrete: boolean;
    }
  | {
      type: "pointer_relative_motion";
      utime_us: string;
      dx: number;
      dy: number;
      dx_unaccel: number;
      dy_unaccel: number;
    }
  | {
      type: "keyboard_key";
      evdev_code: number;
      state: "pressed" | "released" | "repeated";
    }
  | {
      type: "keyboard_modifiers";
      depressed: number;
      latched: number;
      locked: number;
      layout_index: number;
    }
  | { type: "keyboard_focus"; focused: boolean }
  | { type: "heartbeat"; seq: string }
  | { type: "frame_ack"; seq: string }
  | { type: "request_resync"; client_id: string; surface_id: string };
