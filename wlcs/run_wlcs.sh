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

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXCLUDED_FILE="${SCRIPT_DIR}/excluded_tests.txt"

if [[ -n "${WLCS_BIN:-}" ]]; then
  RUNNER="${WLCS_BIN}"
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists wlcs; then
  RUNNER="$(pkg-config --variable=test_runner wlcs)"
elif [[ -x /usr/lib/x86_64-linux-gnu/wlcs/wlcs ]]; then
  RUNNER=/usr/lib/x86_64-linux-gnu/wlcs/wlcs
elif [[ -x /usr/lib/aarch64-linux-gnu/wlcs/wlcs ]]; then
  RUNNER=/usr/lib/aarch64-linux-gnu/wlcs/wlcs
elif [[ -x /usr/lib/wlcs/wlcs ]]; then
  RUNNER=/usr/lib/wlcs/wlcs
else
  echo "Error: could not locate wlcs test runner (install the 'wlcs' package or set WLCS_BIN)." >&2
  exit 1
fi

if [[ -n "${WLCS_SO:-}" ]]; then
  MODULE="${WLCS_SO}"
else
  TARGET_DIR="${CARGO_TARGET_DIR:-${SCRIPT_DIR}/target}"
  MODULE="${TARGET_DIR}/release/libwprs_wlcs.so"
fi

if [[ ! -x "${RUNNER}" ]]; then
  echo "Error: wlcs runner is not executable: ${RUNNER}" >&2
  exit 1
fi

if [[ ! -f "${MODULE}" ]]; then
  echo "Error: wprs-wlcs module not found: ${MODULE}" >&2
  echo "Build it first with: cargo build --manifest-path wlcs/Cargo.toml --locked --release" >&2
  exit 1
fi

EXCLUDE_PATTERNS=()
while IFS= read -r line; do
  line="${line%%#*}"
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  if [[ -n "${line}" ]]; then
    EXCLUDE_PATTERNS+=("${line}")
  fi
done < "${EXCLUDED_FILE}"

IFS=':'
EXCLUDE_FILTER="${EXCLUDE_PATTERNS[*]}"
unset IFS

EXTRA_ARGS=("$@")
HAS_GTEST_FILTER=0
for arg in "${EXTRA_ARGS[@]}"; do
  if [[ "${arg}" == --gtest_filter* ]]; then
    HAS_GTEST_FILTER=1
    break
  fi
done

if [[ "${HAS_GTEST_FILTER}" -eq 0 && -n "${EXCLUDE_FILTER}" ]]; then
  exec "${RUNNER}" "${MODULE}" "--gtest_filter=-${EXCLUDE_FILTER}" "${EXTRA_ARGS[@]}"
else
  exec "${RUNNER}" "${MODULE}" "${EXTRA_ARGS[@]}"
fi
