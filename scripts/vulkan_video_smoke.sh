#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Real-GPU & Lavapipe Vulkan Video encode/decode validation smoke suite (`19.5`).
#
# Runs `wprsd` and `wprsc` Vulkan Video test suites with Khronos Validation +
# Synchronization Validation enabled, optional Nightly AddressSanitizer, and an
# optional `mpv --vo=dmabuf-wayland` NV12 end-to-end check (`20.7.A`).

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/vulkan_video_smoke.sh [OPTIONS]

Options:
  --asan         Also run Nightly ASan on wprsd Vulkan + wprsc video/hw_video tests.
  --mpv          Run optional NV12 `mpv --vo=dmabuf-wayland` E2E smoke check.
  --require-gpu  Fail if no hardware Vulkan Video GPU (or mpv when --mpv) is found.
  -h, --help     Show this help text.
EOF
}

RUN_ASAN=0
RUN_MPV=0
REQUIRE_GPU=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --asan) RUN_ASAN=1 ;;
    --mpv) RUN_MPV=1 ;;
    --require-gpu) REQUIRE_GPU=1 ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# Enable Khronos Validation + Synchronization Validation across every Vulkan call.
export VK_INSTANCE_LAYERS="${VK_INSTANCE_LAYERS:-VK_LAYER_KHRONOS_validation}"
export VK_KHRONOS_VALIDATION_VALIDATE_SYNC="true"
export VK_KHRONOS_VALIDATION_SYNCVAL_SUBMIT_TIME_VALIDATION="true"
export VK_KHRONOS_VALIDATION_REPORT_FLAGS="error,warn"
export TRACY_NO_INVARIANT_CHECK=1

echo "==> Checking Vulkan runtime and video extensions"
HW_VIDEO_GPU=0
if command -v vulkaninfo >/dev/null 2>&1; then
  VINFO="$(vulkaninfo --summary 2>&1 || true)"
  echo "${VINFO}" | sed -n '1,40p'
  if vulkaninfo 2>/dev/null | grep -Eq 'VK_KHR_video_(encode|decode)_queue'; then
    HW_VIDEO_GPU=1
    echo "Detected hardware Vulkan Video queue extensions."
  else
    echo "No hardware Vulkan Video queue extensions reported by vulkaninfo."
  fi
else
  echo "vulkaninfo not installed; continuing with cargo Vulkan tests."
fi

if [[ "${REQUIRE_GPU}" -eq 1 && "${HW_VIDEO_GPU}" -eq 0 ]]; then
  echo "ERROR: --require-gpu set, but no hardware Vulkan Video GPU was detected." >&2
  exit 1
fi

echo "==> Running wprsd Vulkan compute + Vulkan Video encode tests (Validation + SyncVal)"
cargo test -p wprsd --locked --features vulkan,av1 --lib -- server::vulkan:: --nocapture

echo "==> Running wprsc Vulkan Video decode + bitstream + hw_video tests (Validation + SyncVal)"
cargo test -p wprsc --locked --features vulkan,av1 --lib -- video:: --nocapture
cargo test -p wprsc --locked --features vulkan,av1 --lib -- client::hw_video:: --nocapture
cargo test -p wprsc --locked --features vulkan,av1 --lib -- client::color_representation:: --nocapture

if [[ "${RUN_ASAN}" -eq 1 ]]; then
  echo "==> Running Nightly ASan on wprsd Vulkan + wprsc video/hw_video tests"
  RUSTFLAGS="-Z sanitizer=address --cfg=rustix_use_libc" \
    cargo +nightly test -p wprsd --locked --features vulkan,av1 --lib -- server::vulkan::
  RUSTFLAGS="-Z sanitizer=address --cfg=rustix_use_libc" \
    cargo +nightly test -p wprsc --locked --features vulkan,av1 --lib -- video::
  RUSTFLAGS="-Z sanitizer=address --cfg=rustix_use_libc" \
    cargo +nightly test -p wprsc --locked --features vulkan,av1 --lib -- client::hw_video::
fi

if [[ "${RUN_MPV}" -eq 1 ]]; then
  echo "==> Running NV12 mpv --vo=dmabuf-wayland smoke check"
  if ! command -v mpv >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1; then
    if [[ "${REQUIRE_GPU}" -eq 1 ]]; then
      echo "ERROR: --mpv with --require-gpu requires both mpv and ffmpeg on PATH." >&2
      exit 1
    fi
    echo "Skipping --mpv check (mpv or ffmpeg not installed)."
    exit 0
  fi
  if [[ -z "${WAYLAND_DISPLAY:-}" ]]; then
    if [[ "${REQUIRE_GPU}" -eq 1 ]]; then
      echo "ERROR: --mpv with --require-gpu requires a live WAYLAND_DISPLAY host compositor." >&2
      exit 1
    fi
    echo "Skipping --mpv check (WAYLAND_DISPLAY is unset)."
    exit 0
  fi

  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/wprs-vulkan-video-smoke.XXXXXX")"
  cleanup_mpv() {
    if [[ -n "${WPRSC_PID:-}" ]]; then kill "${WPRSC_PID}" 2>/dev/null || true; fi
    if [[ -n "${WPRSD_PID:-}" ]]; then kill "${WPRSD_PID}" 2>/dev/null || true; fi
    rm -rf "${TMP_DIR}"
  }
  trap cleanup_mpv EXIT

  TEST_CLIP="${TMP_DIR}/nv12_probe.mkv"
  ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=640x360:rate=30:duration=2 \
    -pix_fmt yuv420p -c:v libx264 -profile:v main -y "${TEST_CLIP}"

  cargo build --locked --bin wprsd --features vulkan,av1
  cargo build --locked --bin wprsc --features vulkan,av1

  SOCK_PATH="${TMP_DIR}/wprs.sock"
  WPRSD_WAYLAND="wprs-smoke-$$"
  target/debug/wprsd --socket "${SOCK_PATH}" --wayland-display "${WPRSD_WAYLAND}" \
    >"${TMP_DIR}/wprsd.log" 2>&1 &
  WPRSD_PID=$!

  for _ in $(seq 1 50); do
    if [[ -S "${SOCK_PATH}" ]]; then break; fi
    sleep 0.1
  done

  target/debug/wprsc --socket "${SOCK_PATH}" >"${TMP_DIR}/wprsc.log" 2>&1 &
  WPRSC_PID=$!
  sleep 1

  WAYLAND_DISPLAY="${WPRSD_WAYLAND}" timeout 15s \
    mpv --no-config --no-audio --vo=dmabuf-wayland --hwdec=auto-safe \
    --frames=30 --really-quiet "${TEST_CLIP}"

  echo "NV12 mpv --vo=dmabuf-wayland smoke check passed."
fi

echo "==> Vulkan Video smoke suite completed cleanly."
