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
#   WASM_OPT         Optional Binaryen wasm-opt binary (default: wasm-opt)
#   WASM_RUSTFLAGS   Optional RUSTFLAGS for the wasm32 build (default: -C target-feature=+simd128)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WEB_DIR="${SCRIPT_DIR}/web"
OUT_DIR="${1:-${WEB_DIR}/dist}"

case "${OUT_DIR}" in
  "" | "/" | "." | "..")
    echo "Error: refusing unsafe OUT_DIR '${OUT_DIR}'." >&2
    exit 1
    ;;
esac

CARGO_BIN="${CARGO:-cargo}"
if [[ -z "${TSC:-}" && -x "${WEB_DIR}/node_modules/.bin/tsc" ]]; then
  TSC_BIN="${WEB_DIR}/node_modules/.bin/tsc"
else
  TSC_BIN="${TSC:-tsc}"
fi
WASM_OPT_BIN="${WASM_OPT:-wasm-opt}"
WASM_TARGET="wasm32-unknown-unknown"
WASM_RUSTFLAGS="${WASM_RUSTFLAGS:--C target-feature=+simd128}"

export CC_wasm32_unknown_unknown="${CC_wasm32_unknown_unknown:-clang}"
export AR_wasm32_unknown_unknown="${AR_wasm32_unknown_unknown:-llvm-ar}"
export CFLAGS_wasm32_unknown_unknown="${CFLAGS_wasm32_unknown_unknown:--O3 -msimd128 -mbulk-memory -msign-ext -mnontrapping-fptoint}"

if ! command -v "${TSC_BIN}" >/dev/null 2>&1; then
  echo "Error: TypeScript compiler '${TSC_BIN}' not found on PATH (set TSC=/path/to/tsc)." >&2
  exit 1
fi

echo "==> Building wprsc-web (${WASM_TARGET}, wasm-release)..."
(
  cd "${REPO_ROOT}"
  RUSTFLAGS="${WASM_RUSTFLAGS}" "${CARGO_BIN}" build \
    --target "${WASM_TARGET}" \
    --profile wasm-release \
    -p wprsc-web \
    --locked
)

TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"
WASM_ARTIFACT="${TARGET_DIR}/${WASM_TARGET}/wasm-release/wprsc_web.wasm"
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

if command -v "${WASM_OPT_BIN}" >/dev/null 2>&1; then
  echo "==> Running ${WASM_OPT_BIN} -O4 on wprsc_web.wasm..."
  "${WASM_OPT_BIN}" -O4 \
    --enable-simd \
    --enable-bulk-memory \
    --enable-sign-ext \
    --enable-nontrapping-float-to-int \
    --enable-multivalue \
    --enable-reference-types \
    --strip-debug \
    -o "${OUT_DIR}/wprsc_web.wasm" \
    "${WASM_ARTIFACT}"
else
  echo "==> Note: ${WASM_OPT_BIN} not found on PATH; copying un-optimized wprsc_web.wasm."
  cp "${WASM_ARTIFACT}" "${OUT_DIR}/wprsc_web.wasm"
fi

echo "==> Bundle ready at ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
