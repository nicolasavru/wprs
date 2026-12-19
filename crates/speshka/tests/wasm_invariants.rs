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

//! WebAssembly (`wasm32`) allocator alignment, size ceiling, and zero-trap
//! inner pixel loop invariants.
//!
//! Pure-Rust allocator and 32-bit bounds tests run unconditionally on every
//! host. The `.wasm` disassembly and size check is `#[ignore]` by default so
//! standard native test runs do not require `wasm32-unknown-unknown` or
//! `llvm-objdump`; run it against an unstripped `wasm-release` build via:
//!
//! ```sh
//! RUSTFLAGS="-C target-feature=+simd128 -C strip=none" \
//!   cargo build --target wasm32-unknown-unknown --profile wasm-release -p wprsc-web --locked
//! WPRS_WASM_INVARIANTS_PATH=target/wasm32-unknown-unknown/wasm-release/wprsc_web.wasm \
//!   cargo test -p speshka --locked --test wasm_invariants -- --ignored
//! ```

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::process::Command;

#[cfg(not(target_arch = "wasm32"))]
struct WasmFunction {
    name: String,
    insns: Vec<(String, String)>,
}

#[cfg(not(target_arch = "wasm32"))]
fn extract_angle_symbol(text: &str) -> Option<&str> {
    let start = text.find('<')?;
    let end = text.rfind('>')?;
    (end > start + 1).then(|| &text[start + 1..end])
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_wasm_disasm(stdout: &str) -> Vec<WasmFunction> {
    let mut funcs = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_insns: Vec<(String, String)> = Vec::new();

    for line in stdout.lines() {
        let trimmed_end = line.trim_end();
        if let Some(stripped) = trimmed_end.strip_suffix(':')
            && let Some(sym) = extract_angle_symbol(stripped)
        {
            if let Some(prev) = cur_name.replace(sym.to_owned()) {
                funcs.push(WasmFunction {
                    name: prev,
                    insns: std::mem::take(&mut cur_insns),
                });
            }
            continue;
        }
        if cur_name.is_none() {
            continue;
        }
        let trimmed = line.trim();
        let Some((addr_part, rest)) = trimmed.split_once(':') else {
            continue;
        };
        if u64::from_str_radix(addr_part.trim(), 16).is_err() {
            continue;
        }
        let rest = rest.trim();
        if rest.is_empty() {
            continue;
        }
        let (mnemonic, operands) = match rest.find(char::is_whitespace) {
            Some(pos) => (&rest[..pos], rest[pos..].trim()),
            None => (rest, ""),
        };
        cur_insns.push((mnemonic.to_owned(), operands.to_owned()));
    }
    if let Some(last) = cur_name {
        funcs.push(WasmFunction {
            name: last,
            insns: cur_insns,
        });
    }
    funcs
}

#[cfg(not(target_arch = "wasm32"))]
struct InnerLoopStats {
    loop_count: usize,
    unreachable_in_inner_loops: usize,
    calls_in_inner_loops: usize,
    simd128_insns: usize,
}

#[cfg(not(target_arch = "wasm32"))]
fn analyze_wasm_inner_loops(func: &WasmFunction) -> InnerLoopStats {
    struct Frame {
        is_loop: bool,
        has_child_loop: bool,
        unreachable_count: usize,
        call_count: usize,
    }

    let mut stack: Vec<Frame> = Vec::new();
    let mut stats = InnerLoopStats {
        loop_count: 0,
        unreachable_in_inner_loops: 0,
        calls_in_inner_loops: 0,
        simd128_insns: 0,
    };

    for (mnemonic, _) in &func.insns {
        if mnemonic.starts_with("v128.")
            || mnemonic.starts_with("i8x16.")
            || mnemonic.starts_with("i16x8.")
            || mnemonic.starts_with("i32x4.")
            || mnemonic.starts_with("i64x2.")
        {
            stats.simd128_insns += 1;
        }
        match mnemonic.as_str() {
            "loop" => {
                if let Some(top) = stack.last_mut() {
                    top.has_child_loop = true;
                }
                stack.push(Frame {
                    is_loop: true,
                    has_child_loop: false,
                    unreachable_count: 0,
                    call_count: 0,
                });
            },
            "block" | "if" | "try" | "try_table" => {
                stack.push(Frame {
                    is_loop: false,
                    has_child_loop: false,
                    unreachable_count: 0,
                    call_count: 0,
                });
            },
            "end" => {
                if let Some(frame) = stack.pop() {
                    if frame.is_loop {
                        if !frame.has_child_loop {
                            stats.loop_count += 1;
                            stats.unreachable_in_inner_loops += frame.unreachable_count;
                            stats.calls_in_inner_loops += frame.call_count;
                        }
                        if let Some(parent) = stack.last_mut() {
                            parent.has_child_loop = true;
                        }
                    } else if let Some(parent) = stack.last_mut() {
                        parent.has_child_loop |= frame.has_child_loop;
                        parent.unreachable_count += frame.unreachable_count;
                        parent.call_count += frame.call_count;
                    }
                }
            },
            "unreachable" => {
                if let Some(top) = stack.last_mut() {
                    top.unreachable_count += 1;
                }
            },
            "call" | "call_indirect" | "return_call" | "return_call_indirect" => {
                if let Some(top) = stack.last_mut() {
                    top.call_count += 1;
                }
            },
            _ => {},
        }
    }
    stats
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_wasm_artifact_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("WPRS_WASM_INVARIANTS_PATH") {
        return PathBuf::from(explicit);
    }
    if let Ok(target_dir) = std::env::var("CARGO_TARGET_DIR") {
        return Path::new(&target_dir)
            .join("wasm32-unknown-unknown")
            .join("wasm-release")
            .join("wprsc_web.wasm");
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("target/wasm32-unknown-unknown/wasm-release/wprsc_web.wasm")
}

#[cfg(not(target_arch = "wasm32"))]
fn wasm_non_custom_section_bytes(bytes: &[u8]) -> usize {
    assert!(
        bytes.len() >= 8 && &bytes[..8] == b"\0asm\x01\x00\x00\x00",
        "Invalid WebAssembly binary header."
    );
    let mut pos = 8usize;
    let mut non_custom_bytes = 8usize;
    while pos < bytes.len() {
        let start = pos;
        let section_id = bytes[pos];
        pos += 1;
        let mut section_len = 0usize;
        let mut shift = 0u32;
        loop {
            assert!(
                pos < bytes.len(),
                "Truncated WebAssembly section LEB128 length."
            );
            let b = bytes[pos];
            pos += 1;
            section_len |= usize::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
            assert!(shift < 35, "Overlong WebAssembly LEB128 section length.");
        }
        let end = pos
            .checked_add(section_len)
            .expect("WebAssembly section length overflow");
        assert!(end <= bytes.len(), "Truncated WebAssembly section payload.");
        if section_id != 0 {
            non_custom_bytes += end - start;
        }
        pos = end;
    }
    non_custom_bytes
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use speshka::format::TILE_H;
    use speshka::format::TILE_PIXELS;
    use speshka::format::TILE_W;
    use speshka::format::packed_palette_indices_len;
    use speshka::zstd_alloc::ZSTD_ALLOC_ALIGN;
    use speshka::zstd_alloc::aligned_zstd_alloc;
    use speshka::zstd_alloc::aligned_zstd_free;

    #[cfg(not(target_arch = "wasm32"))]
    use super::*;

    #[test]
    fn zstd_alloc_custom_mem_16b_alignment_contract() {
        assert_eq!(ZSTD_ALLOC_ALIGN, 16);
        assert!(ZSTD_ALLOC_ALIGN.is_power_of_two());

        // Null free must be a no-op.
        // SAFETY: `aligned_zstd_free` explicitly specifies null as a safe no-op.
        unsafe { aligned_zstd_free(ptr::null_mut(), ptr::null_mut()) };

        for huge in [usize::MAX, usize::MAX - 15, (isize::MAX as usize) + 1] {
            // SAFETY: Overflowing sizes must return null without allocating.
            let p = unsafe { aligned_zstd_alloc(ptr::null_mut(), huge) };
            assert!(p.is_null(), "Expected NULL for overflowing size {huge}.");
        }

        let sizes = [0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 64, 4096, 65_536];
        let mut ptrs = Vec::with_capacity(sizes.len());
        for &size in &sizes {
            // SAFETY: Valid allocation size; every returned non-null pointer is freed below.
            let p = unsafe { aligned_zstd_alloc(ptr::null_mut(), size) };
            assert!(!p.is_null(), "Allocation failed for size {size}.");
            assert_eq!(
                p.addr() % ZSTD_ALLOC_ALIGN,
                0,
                "Pointer {p:?} for size {size} is not {ZSTD_ALLOC_ALIGN}-byte aligned."
            );
            if size > 0 {
                // SAFETY: `p` is valid for writes of `size` bytes until freed below.
                unsafe {
                    p.cast::<u8>().write(0x5A);
                    assert_eq!(p.cast::<u8>().read(), 0x5A);
                    if size > 1 {
                        p.cast::<u8>().add(size - 1).write(0xA5);
                        assert_eq!(p.cast::<u8>().read(), 0x5A);
                        assert_eq!(p.cast::<u8>().add(size - 1).read(), 0xA5);
                    }
                }
            }
            ptrs.push(p);
        }
        for p in ptrs {
            // SAFETY: Each `p` came from `aligned_zstd_alloc` above and is freed once.
            unsafe { aligned_zstd_free(ptr::null_mut(), p) };
        }
    }

    #[test]
    fn wasm32_tile_geometry_and_packed_len_fit_in_u32() {
        let tile_bytes = TILE_W
            .checked_mul(TILE_H)
            .and_then(|px| px.checked_mul(4))
            .expect("tile byte size overflow");
        assert_eq!(TILE_W * TILE_H, TILE_PIXELS);
        assert!(u32::try_from(tile_bytes).is_ok());

        for n_colors in [1usize, 2, 3, 4, 5, 16, 17, 256] {
            let packed = packed_palette_indices_len(TILE_PIXELS, n_colors);
            assert!(packed <= TILE_PIXELS);
            assert!(u32::try_from(packed).is_ok());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "Requires a pre-built unstripped `wasm-release` wprsc_web.wasm and `llvm-objdump`."]
    fn wasm_release_size_alloc_and_zero_trap_inner_loops() {
        // Ceiling on non-custom WebAssembly sections (matching stripped `wasm-release`
        // payload size without DWARF/name sections).
        const MAX_STRIPPED_WASM_BYTES: usize = 2 * 1024 * 1024; // 2.0 MiB

        let wasm_path = resolve_wasm_artifact_path();
        assert!(
            wasm_path.is_file(),
            "WASM artifact not found at `{}` (set WPRS_WASM_INVARIANTS_PATH).",
            wasm_path.display()
        );

        let raw_bytes = std::fs::read(&wasm_path).expect("read wasm artifact");
        let stripped_size = wasm_non_custom_section_bytes(&raw_bytes);
        assert!(
            stripped_size > 0 && stripped_size <= MAX_STRIPPED_WASM_BYTES,
            "WASM artifact `{}` non-custom section size {stripped_size} B outside (0, {MAX_STRIPPED_WASM_BYTES}] B.",
            wasm_path.display()
        );

        let objdump = std::env::var("LLVM_OBJDUMP").unwrap_or_else(|_| "llvm-objdump".to_owned());
        let output = Command::new(&objdump)
            .args(["-d", "-C", "--no-show-raw-insn"])
            .arg(&wasm_path)
            .output()
            .unwrap_or_else(|err| panic!("Failed to spawn `{objdump}`: {err}"));
        assert!(
            output.status.success(),
            "`{objdump} -d -C {}` failed with {}: {}",
            wasm_path.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).expect("llvm-objdump output not UTF-8");
        let funcs = parse_wasm_disasm(&stdout);
        assert!(
            !funcs.is_empty(),
            "No named functions found in `{}`; rebuild with `RUSTFLAGS=\"... -C strip=none\"`.",
            wasm_path.display()
        );

        // 1. Verify 16-byte `customMem` allocator symbols are linked and trap-free.
        for required in [
            "speshka::zstd_alloc::aligned_zstd_alloc",
            "speshka::zstd_alloc::aligned_zstd_free",
        ] {
            let matched: Vec<&WasmFunction> = funcs.iter().filter(|f| f.name == required).collect();
            assert_eq!(
                matched.len(),
                1,
                "Expected exactly 1 `{required}` symbol in `{}`, found {}.",
                wasm_path.display(),
                matched.len()
            );
            let traps = matched[0]
                .insns
                .iter()
                .filter(|(m, _)| m == "unreachable")
                .count();
            assert_eq!(
                traps, 0,
                "Unexpected `unreachable` trap(s) in `{required}` ({traps})."
            );
        }

        // 2. Verify `UnfilterAosZstdRows` (which inlines `row_up_subgreen_bgr3_to_bgra`
        //    and `subgreen_bgr3_to_bgra` on both `scalar` and `wasm_simd128` tiers)
        //    emits zero bounds-check `unreachable` traps and zero calls inside every
        //    inner pixel loop.
        let unfilter_funcs: Vec<&WasmFunction> = funcs
            .iter()
            .filter(|f| {
                f.name.contains("dispatch_unsafe_out_of_line::<")
                    && f.name.contains("UnfilterAosZstdRows<")
            })
            .collect();
        assert!(
            unfilter_funcs.len() >= 2,
            "Expected >= 2 `UnfilterAosZstdRows` symbols in `{}`, found {}.",
            wasm_path.display(),
            unfilter_funcs.len()
        );
        for func in unfilter_funcs {
            let stats = analyze_wasm_inner_loops(func);
            assert!(
                stats.loop_count > 0,
                "Expected at least one inner pixel loop in `{}`.",
                func.name
            );
            assert_eq!(
                stats.unreachable_in_inner_loops, 0,
                "Bounds-check `unreachable` trap(s) inside inner pixel loop of `{}`: {}",
                func.name, stats.unreachable_in_inner_loops
            );
            assert_eq!(
                stats.calls_in_inner_loops, 0,
                "Unexpected call(s) inside inner pixel loop of `{}`: {}",
                func.name, stats.calls_in_inner_loops
            );
            if func.name.contains("wasm_simd128::Tier") {
                assert!(
                    stats.simd128_insns > 0,
                    "Expected SIMD128 instructions in `{}`.",
                    func.name
                );
            }
        }
    }
}
