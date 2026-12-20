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

USE_ASAN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--asan" ]]; then
    USE_ASAN=1
  else
    EXTRA_ARGS+=("${arg}")
  fi
done

locate_clang_asan_rt() {
  if [[ -n "${ASAN_RT:-}" ]]; then
    if [[ -f "${ASAN_RT}" ]]; then
      printf '%s\n' "${ASAN_RT}"
      return 0
    fi
    return 1
  fi
  local cc="${CLANG:-clang}"
  if ! command -v "${cc}" >/dev/null 2>&1; then
    return 1
  fi
  local arch
  arch="$(uname -m)"
  local cand path runtime_dir
  for cand in "libclang_rt.asan-${arch}.so" "libclang_rt.asan.so"; do
    path="$("${cc}" --print-file-name="${cand}" 2>/dev/null || true)"
    if [[ -n "${path}" && -f "${path}" ]]; then
      printf '%s\n' "${path}"
      return 0
    fi
  done
  runtime_dir="$("${cc}" -print-runtime-dir 2>/dev/null || true)"
  if [[ -n "${runtime_dir}" ]]; then
    for cand in "libclang_rt.asan-${arch}.so" "libclang_rt.asan.so"; do
      if [[ -f "${runtime_dir}/${cand}" ]]; then
        printf '%s\n' "${runtime_dir}/${cand}"
        return 0
      fi
    done
  fi
  return 1
}

if [[ -n "${WLCS_BIN:-}" ]]; then
  RUNNER="${WLCS_BIN}"
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists wlcs; then
  RUNNER="$(pkg-config --variable=test_runner wlcs)"
elif [[ -x /usr/libexec/wlcs/wlcs ]]; then
  RUNNER=/usr/libexec/wlcs/wlcs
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

if [[ -n "${WLCS_MODULE:-}" ]]; then
  MODULE="${WLCS_MODULE}"
elif [[ -n "${WLCS_SO:-}" ]]; then
  MODULE="${WLCS_SO}"
else
  TARGET_DIR="${CARGO_TARGET_DIR:-${SCRIPT_DIR}/target}"
  if [[ "${USE_ASAN}" -eq 1 ]]; then
    WLCS_TARGET="${WLCS_TARGET:-$(uname -m)-unknown-linux-gnu}"
    MODULE="${TARGET_DIR}/${WLCS_TARGET}/debug/libwprs_wlcs.so"
  else
    MODULE="${TARGET_DIR}/release/libwprs_wlcs.so"
  fi
fi

if [[ ! -x "${RUNNER}" ]]; then
  echo "Error: wlcs runner is not executable: ${RUNNER}" >&2
  exit 1
fi

if [[ ! -f "${MODULE}" ]]; then
  echo "Error: wprs-wlcs module not found: ${MODULE}" >&2
  if [[ "${USE_ASAN}" -eq 1 ]]; then
    echo "Build it first with: RUSTFLAGS=\"-C target-cpu=x86-64-v3 -Z sanitizer=address --cfg=rustix_use_libc\" cargo +nightly build --manifest-path wlcs/Cargo.toml --locked --target x86_64-unknown-linux-gnu" >&2
  else
    echo "Build it first with: cargo build --manifest-path wlcs/Cargo.toml --locked --release" >&2
  fi
  exit 1
fi

if [[ "${USE_ASAN}" -eq 1 ]]; then
  ASAN_RT_PATH="$(locate_clang_asan_rt || true)"
  if [[ -z "${ASAN_RT_PATH}" ]]; then
    echo "Error: could not locate Clang shared ASan runtime (libclang_rt.asan-*.so); install 'clang' or set ASAN_RT." >&2
    exit 1
  fi
  export LD_PRELOAD="${ASAN_RT_PATH}${LD_PRELOAD:+:${LD_PRELOAD}}"
  export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:allow_user_segv_handler=1:symbolize=1}"
  export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"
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
