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

# Builds the wprsc-web browser bundle (`wprsc_web.wasm` + compiled TypeScript
# ES modules + HTML/CSS) into an output directory suitable for
# `WPRS_WEB_DIST_DIR` compile-time embedding in `wprs-web-proxy` or serving via
# `wprs-web-proxy --static-dir`.
#
# Usage:
#   ./crates/wprsc-web/build_web.sh [OUTPUT_DIR]
#
# Environment overrides:
#   CARGO            Cargo binary (default: cargo)
#   CARGO_TARGET_DIR Optional Cargo target directory
#   TSC              TypeScript compiler binary (default: tsc)
#   WASM_RUSTFLAGS   Optional RUSTFLAGS for the wasm32 build (default: -C target-feature=+simd128 -C debuginfo=0)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WEB_DIR="${SCRIPT_DIR}/web"
OUT_DIR="${1:-${WEB_DIR}/dist}"

CARGO_BIN="${CARGO:-cargo}"
TSC_BIN="${TSC:-tsc}"
WASM_TARGET="wasm32-unknown-unknown"
WASM_RUSTFLAGS="${WASM_RUSTFLAGS:--C target-feature=+simd128 -C debuginfo=0}"

if ! command -v "${TSC_BIN}" >/dev/null 2>&1; then
  echo "Error: TypeScript compiler '${TSC_BIN}' not found on PATH (set TSC=/path/to/tsc)." >&2
  exit 1
fi

echo "==> Building wprsc-web (${WASM_TARGET}, release)..."
(
  cd "${REPO_ROOT}"
  RUSTFLAGS="${WASM_RUSTFLAGS}" "${CARGO_BIN}" build \
    --target "${WASM_TARGET}" \
    --release \
    -p wprsc-web \
    --locked
)

TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"
WASM_ARTIFACT="${TARGET_DIR}/${WASM_TARGET}/release/wprsc_web.wasm"
if [[ ! -f "${WASM_ARTIFACT}" ]]; then
  echo "Error: expected WASM artifact not found at ${WASM_ARTIFACT}." >&2
  exit 1
fi

echo "==> Compiling TypeScript sources into ${OUT_DIR}..."
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"
"${TSC_BIN}" -p "${WEB_DIR}/tsconfig.json" --outDir "${OUT_DIR}"

echo "==> Copying static shell assets and wprsc_web.wasm..."
cp "${WEB_DIR}/index.html" "${OUT_DIR}/index.html"
cp "${WEB_DIR}/style.css" "${OUT_DIR}/style.css"
cp "${WASM_ARTIFACT}" "${OUT_DIR}/wprsc_web.wasm"

echo "==> Bundle ready at ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
