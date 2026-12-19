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

//! Structural `objdump` codegen invariants for `wprsc` decode hot paths.
//!
//! Guards against silent performance regressions during refactors (missed
//! inlining of per-row SIMD decode/unfilter helpers, unexpected stack probes,
//! legacy non-VEX `movntdq` AVX-to-SSE transitions, and AVX-512 masked byte
//! loads/stores inside inner horizontal loops). Tests are `#[ignore]` in debug
//! builds and run against the live `wprsc` binary in optimized builds:
//!
//! ```sh
//! cargo test -p wprsc --release --test asm_invariants
//! cargo test -p wprsc --profile release-lto --test asm_invariants
//! RUSTFLAGS="-C target-cpu=x86-64" cargo test -p wprsc --release --test asm_invariants
//! ```

#![cfg(all(target_arch = "x86_64", target_os = "linux", not(miri)))]

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

/// Parses `R_X86_64_RELATIVE` GOT entries (`got_addr -> target_addr`) via
/// `objdump -R` so non-LTO PIE indirect calls (`call *off(%rip) # got_addr`)
/// resolve to the exact target symbol just like direct calls under LTO.
fn parse_relative_relocs(binary: &Path) -> HashMap<u64, u64> {
    let output = Command::new("objdump")
        .args(["-R"])
        .arg(binary)
        .output()
        .expect("Failed to spawn `objdump -R`; ensure GNU binutils is installed.");
    assert!(
        output.status.success(),
        "`objdump -R {}` failed with {}: {}",
        binary.display(),
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout =
        String::from_utf8(output.stdout).expect("`objdump -R` output was not valid UTF-8.");
    let mut relocs = HashMap::new();
    for line in stdout.lines() {
        let mut fields = line.split_whitespace();
        let Some(offset_hex) = fields.next() else {
            continue;
        };
        let Some(kind) = fields.next() else {
            continue;
        };
        if kind != "R_X86_64_RELATIVE" {
            continue;
        }
        let Some(value) = fields.next() else {
            continue;
        };
        let Some(addend_hex) = value.strip_prefix("*ABS*+0x") else {
            continue;
        };
        if let (Ok(got_addr), Ok(target_addr)) = (
            u64::from_str_radix(offset_hex, 16),
            u64::from_str_radix(addend_hex, 16),
        ) {
            relocs.insert(got_addr, target_addr);
        }
    }
    relocs
}

/// Extracts `<symbol>` spanning the outermost `<` and `>` so demangled Rust
/// generics such as `<Type>::method::<false, true>` stay intact.
fn extract_angle_symbol(text: &str) -> Option<&str> {
    let start = text.find('<')?;
    let end = text.rfind('>')?;
    (end > start + 1).then(|| &text[start + 1..end])
}

/// Parses a function header line (`000000000018c100 <symbol>:`).
fn parse_function_header(line: &str) -> Option<(u64, &str)> {
    let stripped = line.strip_suffix(':')?;
    let (addr_hex, rest) = stripped.split_once(' ')?;
    let addr = u64::from_str_radix(addr_hex, 16).ok()?;
    let sym = extract_angle_symbol(rest)?;
    Some((addr, sym))
}

/// Parses a direct jump target address from operands like `176830 <sym+0xd50>`.
fn parse_branch_target(operands: &str) -> Option<u64> {
    let token = operands.split_whitespace().next()?;
    u64::from_str_radix(token, 16).ok()
}

/// Parses an immediate `%rsp` subtraction (`sub $0x48,%rsp` -> `Some(72)`).
fn parse_sub_rsp_imm(mnemonic: &str, operands: &str) -> Option<u64> {
    if mnemonic != "sub" && mnemonic != "subq" {
        return None;
    }
    let (imm_part, dst_part) = operands.split_once(',')?;
    if dst_part.trim() != "%rsp" {
        return None;
    }
    let imm = imm_part.trim().strip_prefix('$')?;
    if let Some(hex) = imm.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).ok()
    } else {
        imm.parse::<u64>().ok()
    }
}

/// Parses a `# <hex_addr> <...>` comment emitted by `objdump` on RIP-relative
/// indirect calls (`call *0x...(%rip) # 5532b0 <_DYNAMIC+0x1348>`).
fn parse_comment_addr(operands: &str) -> Option<u64> {
    let (_, comment) = operands.split_once('#')?;
    let addr_hex = comment.split_whitespace().next()?;
    u64::from_str_radix(addr_hex, 16).ok()
}

fn is_two_bool_first_true(name: &str) -> bool {
    name.contains("<true, ")
}

struct Insn {
    addr: u64,
    mnemonic: String,
    operands: String,
    line: String,
}

struct CallSite {
    target: String,
    line: String,
}

struct FunctionAsm {
    name: String,
    insns: Vec<Insn>,
    calls: Vec<CallSite>,
}

impl FunctionAsm {
    fn has_mnemonic(&self, mnemonic: &str) -> bool {
        self.insns.iter().any(|insn| insn.mnemonic == mnemonic)
    }

    fn has_register(&self, register_prefix: &str) -> bool {
        self.insns
            .iter()
            .any(|insn| insn.operands.contains(register_prefix))
    }

    fn matching_insns(&self, pred: impl Fn(&Insn) -> bool) -> Vec<&str> {
        self.insns
            .iter()
            .filter(|insn| pred(insn))
            .map(|insn| insn.line.as_str())
            .collect()
    }

    fn matching_calls(&self, forbidden: &[&str]) -> Vec<String> {
        self.calls
            .iter()
            .filter(|call| forbidden.iter().any(|pat| call.target.contains(pat)))
            .map(|call| format!("{}  [{}]", call.target, call.line))
            .collect()
    }

    fn stack_probe_lines(&self) -> Vec<String> {
        let mut hits = self.matching_calls(&["__rust_probestack"]);
        for insn in &self.insns {
            if parse_sub_rsp_imm(&insn.mnemonic, &insn.operands) == Some(0x1000) {
                hits.push(format!("inline stack probe  [{}]", insn.line));
            }
        }
        hits
    }

    /// Returns instructions inside true innermost call-free loops.
    ///
    /// A backward branch `(s, e)` is only accepted as a loop when `e` is
    /// reachable from `s` along CFG edges inside `s..=e`, excluding backward
    /// unconditional jumps to shared epilogue/tail blocks.
    fn true_innermost_call_free_loop_insns(&self) -> Vec<&Insn> {
        let n = self.insns.len();
        let addr_to_idx: HashMap<u64, usize> = self
            .insns
            .iter()
            .enumerate()
            .map(|(idx, insn)| (insn.addr, idx))
            .collect();

        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut back_edges: Vec<(usize, usize)> = Vec::new();

        for (idx, insn) in self.insns.iter().enumerate() {
            let is_uncond_jmp = insn.mnemonic == "jmp" || insn.mnemonic == "jmpq";
            let is_ret = insn.mnemonic.starts_with("ret") || insn.mnemonic == "ud2";
            let is_cond_jmp = insn.mnemonic.starts_with('j') && !is_uncond_jmp;

            if !is_uncond_jmp && !is_ret && idx + 1 < n {
                succs[idx].push(idx + 1);
            }
            if (is_uncond_jmp || is_cond_jmp)
                && let Some(target_addr) = parse_branch_target(&insn.operands)
                && let Some(&target_idx) = addr_to_idx.get(&target_addr)
            {
                succs[idx].push(target_idx);
                if target_idx <= idx {
                    back_edges.push((target_idx, idx));
                }
            }
        }

        let mut true_loops: Vec<(usize, usize)> = Vec::new();
        for (start, end) in back_edges {
            let mut visited = vec![false; end - start + 1];
            let mut stack = vec![start];
            visited[0] = true;
            let mut reaches_end = start == end;
            while let Some(u) = stack.pop() {
                if u == end {
                    reaches_end = true;
                    break;
                }
                for &v in &succs[u] {
                    if v >= start && v <= end && !visited[v - start] {
                        visited[v - start] = true;
                        stack.push(v);
                    }
                }
            }
            if reaches_end {
                true_loops.push((start, end));
            }
        }

        let mut in_inner_loop = vec![false; n];
        for &(start, end) in &true_loops {
            let has_child = true_loops.iter().any(|&(s2, e2)| {
                (s2, e2) != (start, end) && ((s2 > start && e2 <= end) || (s2 >= start && e2 < end))
            });
            if has_child {
                continue;
            }
            let has_call = self.insns[start..=end]
                .iter()
                .any(|insn| insn.mnemonic.starts_with("call"));
            if !has_call {
                for flag in &mut in_inner_loop[start..=end] {
                    *flag = true;
                }
            }
        }

        self.insns
            .iter()
            .enumerate()
            .filter_map(|(idx, insn)| in_inner_loop[idx].then_some(insn))
            .collect()
    }
}

struct BinaryAsm {
    label: String,
    functions: Vec<FunctionAsm>,
}

impl BinaryAsm {
    fn load(label: &str, binary_path: &str) -> Self {
        let path = Path::new(binary_path);
        let relocs = parse_relative_relocs(path);
        let output = Command::new("objdump")
            .args(["-d", "-C", "--no-show-raw-insn"])
            .arg(path)
            .output()
            .expect("Failed to spawn `objdump -d -C`; ensure GNU binutils is installed.");
        assert!(
            output.status.success(),
            "`objdump -d -C {}` failed with {}: {}",
            path.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
        let stdout =
            String::from_utf8(output.stdout).expect("`objdump -d -C` output was not valid UTF-8.");

        let mut addr_to_sym: HashMap<u64, String> = HashMap::new();
        let mut raw_funcs: Vec<(String, Vec<Insn>)> = Vec::new();
        let mut cur_name: Option<String> = None;
        let mut cur_insns: Vec<Insn> = Vec::new();

        for line in stdout.lines() {
            if let Some((addr, sym)) = parse_function_header(line) {
                if let Some(prev_name) = cur_name.replace(sym.to_owned()) {
                    raw_funcs.push((prev_name, std::mem::take(&mut cur_insns)));
                }
                addr_to_sym.insert(addr, sym.to_owned());
                continue;
            }
            if cur_name.is_none() {
                continue;
            }
            let trimmed = line.trim();
            let Some((addr_part, rest)) = trimmed.split_once(':') else {
                continue;
            };
            let Ok(addr) = u64::from_str_radix(addr_part.trim(), 16) else {
                continue;
            };
            let rest = rest.trim();
            if rest.is_empty() {
                continue;
            }
            let (mnemonic, operands) = match rest.find(char::is_whitespace) {
                Some(pos) => (&rest[..pos], rest[pos..].trim()),
                None => (rest, ""),
            };
            cur_insns.push(Insn {
                addr,
                mnemonic: mnemonic.to_owned(),
                operands: operands.to_owned(),
                line: trimmed.to_owned(),
            });
        }
        if let Some(last_name) = cur_name {
            raw_funcs.push((last_name, cur_insns));
        }

        let functions = raw_funcs
            .into_iter()
            .map(|(name, insns)| {
                let mut calls = Vec::new();
                for insn in &insns {
                    if insn.mnemonic != "call" && insn.mnemonic != "callq" {
                        continue;
                    }
                    let resolved = if insn.operands.starts_with('*') {
                        parse_comment_addr(&insn.operands)
                            .and_then(|got_addr| relocs.get(&got_addr))
                            .and_then(|target_addr| addr_to_sym.get(target_addr))
                            .cloned()
                            .or_else(|| extract_angle_symbol(&insn.operands).map(str::to_owned))
                    } else {
                        extract_angle_symbol(&insn.operands).map(|sym| {
                            sym.strip_suffix("@plt")
                                .or_else(|| sym.strip_suffix("@PLT"))
                                .unwrap_or(sym)
                                .to_owned()
                        })
                    };
                    if let Some(target) = resolved {
                        calls.push(CallSite {
                            target,
                            line: insn.line.clone(),
                        });
                    }
                }
                FunctionAsm { name, insns, calls }
            })
            .collect();

        Self {
            label: label.to_owned(),
            functions,
        }
    }

    fn find_matching(&self, pred: impl Fn(&FunctionAsm) -> bool) -> Vec<&FunctionAsm> {
        self.functions.iter().filter(|f| pred(f)).collect()
    }

    fn require_matching(
        &self,
        desc: &str,
        min_count: usize,
        pred: impl Fn(&FunctionAsm) -> bool,
    ) -> Vec<&FunctionAsm> {
        let matches = self.find_matching(pred);
        assert!(
            matches.len() >= min_count,
            "Expected at least {min_count} symbol(s) matching `{desc}` in `{}`, found {}.",
            self.label,
            matches.len(),
        );
        matches
    }

    fn assert_no_defined_filtering_symbols(&self, forbidden: &[&str]) {
        let hits: Vec<&str> = self
            .functions
            .iter()
            .filter(|f| {
                f.name.contains("speshka::filtering::")
                    && forbidden.iter().any(|pat| f.name.contains(pat))
            })
            .map(|f| f.name.as_str())
            .collect();
        assert!(
            hits.is_empty(),
            "Unexpected out-of-line filtering helper symbol(s) in `{}`:\n  {}",
            self.label,
            hits.join("\n  "),
        );
    }
}

fn wprsc_asm() -> &'static BinaryAsm {
    static BIN: OnceLock<BinaryAsm> = OnceLock::new();
    BIN.get_or_init(|| BinaryAsm::load("wprsc", env!("CARGO_BIN_EXE_wprsc")))
}

fn assert_no_stack_probes(func: &FunctionAsm) {
    let probes = func.stack_probe_lines();
    assert!(
        probes.is_empty(),
        "Unexpected stack probe in `{}`:\n  {}",
        func.name,
        probes.join("\n  "),
    );
}

fn assert_no_forbidden_calls(func: &FunctionAsm, forbidden: &[&str]) {
    let bad = func.matching_calls(forbidden);
    assert!(
        bad.is_empty(),
        "Forbidden call(s) in `{}`:\n  {}",
        func.name,
        bad.join("\n  "),
    );
}

fn assert_no_legacy_movntdq(func: &FunctionAsm) {
    let bad = func.matching_insns(|insn| insn.mnemonic == "movntdq");
    assert!(
        bad.is_empty(),
        "Legacy non-VEX `movntdq` in `{}` (AVX/AVX-512 <-> SSE transition hazard):\n  {}",
        func.name,
        bad.join("\n  "),
    );
}

fn assert_no_vzeroupper_in_inner_loops(func: &FunctionAsm) {
    let bad: Vec<&str> = func
        .true_innermost_call_free_loop_insns()
        .into_iter()
        .filter(|insn| insn.mnemonic == "vzeroupper")
        .map(|insn| insn.line.as_str())
        .collect();
    assert!(
        bad.is_empty(),
        "Unexpected `vzeroupper` inside hot inner loop of `{}`:\n  {}",
        func.name,
        bad.join("\n  "),
    );
}

fn assert_no_masked_vmovdqu8_in_inner_loops(func: &FunctionAsm) {
    let bad: Vec<&str> = func
        .true_innermost_call_free_loop_insns()
        .into_iter()
        .filter(|insn| {
            insn.mnemonic == "vmovdqu8"
                && insn.operands.contains("{%k")
                && insn.operands.contains('(')
        })
        .map(|insn| insn.line.as_str())
        .collect();
    assert!(
        bad.is_empty(),
        "Masked `vmovdqu8` memory op inside inner horizontal loop of `{}`:\n  {}",
        func.name,
        bad.join("\n  "),
    );
}

#[cfg(test)]
mod tests {
    use super::assert_no_forbidden_calls;
    use super::assert_no_legacy_movntdq;
    use super::assert_no_masked_vmovdqu8_in_inner_loops;
    use super::assert_no_stack_probes;
    use super::assert_no_vzeroupper_in_inner_loops;
    use super::is_two_bool_first_true;
    use super::wprsc_asm;

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn decode_hot_workers_inlined_and_probe_free() {
        let bin = wprsc_asm();

        // Core decode row converters must never outline in `wprsc`.
        bin.assert_no_defined_filtering_symbols(&[
            "subgreen_bgr3_to_bgra",
            "merge_bgrx_alpha_row",
            "row_up",
            "row_sub1_inverse",
            "simd_bytes::splat_row",
            "simd_bytes::copy_row_stream",
        ]);

        // Monomorphization ceiling: at most 2 `HAS_ALPHA` instantiations per x86
        // tier (`<= 8` total across scalar/ssse3/avx2/avx512) so duplicate per-caller
        // closures never sneak back into `UnfilterTilesWorker`.
        let all_unfilter_workers = bin.find_matching(|f| f.name.contains("UnfilterTilesWorker<"));
        assert!(
            all_unfilter_workers.len() <= 8,
            "Monomorphization ceiling exceeded for `UnfilterTilesWorker`: expected <= 8 symbols across all tiers, found {}:\n  {}",
            all_unfilter_workers.len(),
            all_unfilter_workers
                .iter()
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>()
                .join("\n  "),
        );

        // No legacy non-VEX `movntdq` anywhere in AVX2/AVX-512 filtering symbols.
        for func in bin.find_matching(|f| {
            f.name.contains("speshka::filtering::")
                && (f.name.contains("avx2") || f.name.contains("avx512"))
        }) {
            assert_no_legacy_movntdq(func);
        }

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        {
            let avx2_rows = bin.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<UnfilterAosZstdRows>",
                4,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("UnfilterAosZstdRows<")
                },
            );
            for func in avx2_rows {
                assert_no_stack_probes(func);
                // LLVM may share one out-of-line `avx2::row_sub3_inverse_impl`
                // across the four `<STREAM, CONST_ALPHA>` instantiations; check it below.
                assert_no_forbidden_calls(
                    func,
                    &[
                        "row_up",
                        "row_sub1_inverse",
                        "subgreen_bgr3_to_bgra",
                        "decode_palette_",
                        "validate_palette_indices",
                        "merge_bgrx_alpha_row",
                    ],
                );
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                if is_two_bool_first_true(&func.name) {
                    assert!(
                        func.has_mnemonic("vmovntdq"),
                        "Expected VEX `vmovntdq` in streaming `{}`.",
                        func.name,
                    );
                }
            }

            for func in bin.find_matching(|f| f.name.contains("arch::avx2::row_sub3_inverse_impl"))
            {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(func, &["speshka::filtering::"]);
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
            }

            let avx2_workers = bin.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<UnfilterTilesWorker>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("UnfilterTilesWorker<")
                },
            );
            assert!(
                avx2_workers.len() <= 2,
                "Expected at most 2 AVX2 `UnfilterTilesWorker` symbols (1 per HAS_ALPHA), found {}:\n  {}",
                avx2_workers.len(),
                avx2_workers
                    .iter()
                    .map(|f| f.name.as_str())
                    .collect::<Vec<_>>()
                    .join("\n  "),
            );
            for func in avx2_workers {
                assert_no_stack_probes(func);
                // `avx2::validate_palette_indices_impl` and `decode_palette_*_row_impl`
                // are shared across `Leaf`/`Split`/`CachePut` arms and verified below.
                assert_no_forbidden_calls(
                    func,
                    &["::row_", "subgreen_bgr3_to_bgra", "merge_bgrx_alpha_row"],
                );
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                assert!(
                    func.has_register("%ymm") && func.has_mnemonic("vmovntdq"),
                    "Expected `%ymm` and `vmovntdq` in `{}`.",
                    func.name,
                );
            }

            let avx2_palettes =
                bin.require_matching("dispatch_avx2_out_of_line::<DecodePaletteTile>", 1, |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("DecodePaletteTile")
                });
            for func in avx2_palettes {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(func, &["decode_palette_", "validate_palette_indices"]);
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                assert!(
                    func.has_register("%ymm") && func.has_mnemonic("vmovntdq"),
                    "Expected `%ymm` and `vmovntdq` in `{}`.",
                    func.name,
                );
            }

            for func in bin.find_matching(|f| {
                f.name.contains("arch::avx2::validate_palette_indices_impl")
                    || f.name.contains("arch::avx2::decode_palette_")
            }) {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(func, &["speshka::filtering::"]);
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                if !func.name.contains("decode_palette_8bpp_row_impl::<false>") {
                    assert!(
                        func.has_register("%ymm"),
                        "Expected `%ymm` SIMD instructions in `{}`.",
                        func.name,
                    );
                }
            }

            let avx2_jpeg_alpha = bin.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<DecodeJpegAlphaRows>",
                4,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("DecodeJpegAlphaRows<")
                },
            );
            for func in avx2_jpeg_alpha {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &["row_up", "row_sub1_inverse", "merge_bgrx_alpha_row"],
                );
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
                if is_two_bool_first_true(&func.name) {
                    assert!(
                        func.has_mnemonic("vmovntdq"),
                        "Expected VEX `vmovntdq` in streaming `{}`.",
                        func.name,
                    );
                }
            }

            let avx2_jpeg_alpha_in_place = bin.require_matching(
                "dispatch_avx2_out_of_line::<DecodeJpegAlphaRowsInPlace>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("DecodeJpegAlphaRowsInPlace<")
                },
            );
            for func in avx2_jpeg_alpha_in_place {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &["row_up", "row_sub1_inverse", "merge_bgrx_alpha_row"],
                );
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }

            let avx2_copy = bin.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<CopyStridedRowsStream>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("CopyStridedRowsStream<")
                },
            );
            for func in avx2_copy {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                assert!(
                    func.has_register("%ymm") && func.has_mnemonic("vmovntdq"),
                    "Expected `%ymm` and `vmovntdq` in `{}`.",
                    func.name,
                );
            }
        }

        let avx512_rows = bin.require_matching(
            "dispatch_unsafe_avx512_out_of_line::<UnfilterAosZstdRows>",
            4,
            |f| {
                f.name
                    .contains("arch::dispatch_unsafe_avx512_out_of_line::<")
                    && f.name.contains("UnfilterAosZstdRows<")
            },
        );
        for func in avx512_rows {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &["speshka::filtering::"]);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert_no_masked_vmovdqu8_in_inner_loops(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
            if is_two_bool_first_true(&func.name) {
                assert!(
                    func.has_mnemonic("vmovntdq"),
                    "Expected EVEX/VEX `vmovntdq` in streaming `{}`.",
                    func.name,
                );
            }
        }

        let avx512_workers = bin.require_matching(
            "dispatch_unsafe_avx512_out_of_line::<UnfilterTilesWorker>",
            2,
            |f| {
                f.name
                    .contains("arch::dispatch_unsafe_avx512_out_of_line::<")
                    && f.name.contains("UnfilterTilesWorker<")
            },
        );
        assert!(
            avx512_workers.len() <= 2,
            "Expected at most 2 AVX-512 `UnfilterTilesWorker` symbols (1 per HAS_ALPHA), found {}:\n  {}",
            avx512_workers.len(),
            avx512_workers
                .iter()
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>()
                .join("\n  "),
        );
        for func in avx512_workers {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(
                func,
                &["::row_", "subgreen_bgr3_to_bgra", "merge_bgrx_alpha_row"],
            );
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert!(
                func.has_register("%zmm") && func.has_mnemonic("vmovntdq"),
                "Expected `%zmm` and `vmovntdq` in `{}`.",
                func.name,
            );
        }

        let avx512_palettes =
            bin.require_matching("dispatch_avx512_out_of_line::<DecodePaletteTile>", 1, |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("DecodePaletteTile")
            });
        for func in avx512_palettes {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &["decode_palette_", "validate_palette_indices"]);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert!(
                func.has_register("%zmm") && func.has_mnemonic("vmovntdq"),
                "Expected `%zmm` and `vmovntdq` in `{}`.",
                func.name,
            );
        }

        for func in bin.find_matching(|f| {
            f.name
                .contains("arch::avx512::validate_palette_indices_impl")
                || f.name.contains("arch::avx512::decode_palette_")
        }) {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &["speshka::filtering::"]);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            if !func.name.contains("decode_palette_8bpp_row_impl::<false>") {
                assert!(
                    func.has_register("%zmm"),
                    "Expected `%zmm` SIMD instructions in `{}`.",
                    func.name,
                );
            }
        }

        let avx512_jpeg_alpha = bin.require_matching(
            "dispatch_unsafe_avx512_out_of_line::<DecodeJpegAlphaRows>",
            4,
            |f| {
                f.name
                    .contains("arch::dispatch_unsafe_avx512_out_of_line::<")
                    && f.name.contains("DecodeJpegAlphaRows<")
            },
        );
        for func in avx512_jpeg_alpha {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(
                func,
                &["row_up", "row_sub1_inverse", "merge_bgrx_alpha_row"],
            );
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
            if is_two_bool_first_true(&func.name) {
                assert!(
                    func.has_mnemonic("vmovntdq"),
                    "Expected EVEX/VEX `vmovntdq` in streaming `{}`.",
                    func.name,
                );
            }
        }

        let avx512_jpeg_alpha_in_place = bin.require_matching(
            "dispatch_avx512_out_of_line::<DecodeJpegAlphaRowsInPlace>",
            2,
            |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("DecodeJpegAlphaRowsInPlace<")
            },
        );
        for func in avx512_jpeg_alpha_in_place {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(
                func,
                &["row_up", "row_sub1_inverse", "merge_bgrx_alpha_row"],
            );
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert_no_masked_vmovdqu8_in_inner_loops(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
        }

        let avx512_copy = bin.require_matching(
            "dispatch_unsafe_avx512_out_of_line::<CopyStridedRowsStream>",
            2,
            |f| {
                f.name
                    .contains("arch::dispatch_unsafe_avx512_out_of_line::<")
                    && f.name.contains("CopyStridedRowsStream<")
            },
        );
        for func in avx512_copy {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert!(
                func.has_register("%zmm") && func.has_mnemonic("vmovntdq"),
                "Expected `%zmm` and `vmovntdq` in `{}`.",
                func.name,
            );
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn band_reprow_decode_simd_and_streaming_invariants() {
        let dec = wprsc_asm();

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        {
            for func in dec.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<UnfilterBandRepRowRows>",
                4,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("UnfilterBandRepRowRows<")
                },
            ) {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
                if is_two_bool_first_true(&func.name) {
                    assert!(
                        func.has_mnemonic("vmovntdq"),
                        "Expected VEX `vmovntdq` in streaming `{}`.",
                        func.name,
                    );
                }
            }

            for func in
                dec.find_matching(|f| f.name.contains("arch::avx2::decode_sc_band_subtmpl_impl"))
            {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                // Guard against per-band stack zero-init (`memset`) and per-column
                // tail `memcpy` regressions in the AVX2 `_SC` decoder.
                assert_no_forbidden_calls(func, &["memset", "memcpy"]);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }
        }

        for func in dec.require_matching(
            "dispatch_unsafe_avx512_out_of_line::<UnfilterBandRepRowRows>",
            4,
            |f| {
                f.name
                    .contains("arch::dispatch_unsafe_avx512_out_of_line::<")
                    && f.name.contains("UnfilterBandRepRowRows<")
            },
        ) {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
            if is_two_bool_first_true(&func.name) {
                assert!(
                    func.has_mnemonic("vmovntdq"),
                    "Expected EVEX/VEX `vmovntdq` in streaming `{}`.",
                    func.name,
                );
            }
        }

        for func in
            dec.find_matching(|f| f.name.contains("arch::avx512::decode_sc_band_subtmpl_impl"))
        {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert_no_forbidden_calls(func, &["memset", "memcpy"]);
            assert!(
                func.has_register("%ymm"),
                "Expected `%ymm` SIMD instructions in `{}`.",
                func.name,
            );
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn strip_rans_decode_simd_and_streaming_invariants() {
        let dec = wprsc_asm();

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        {
            for func in dec.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<UnfilterStripRansRows>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("UnfilterStripRansRows<")
                },
            ) {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert_no_vzeroupper_in_inner_loops(func);
                assert!(
                    !func.has_mnemonic("vpgatherdd"),
                    "Unexpected `vpgatherdd` in `{}`.",
                    func.name,
                );
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
                if func.name.contains("UnfilterStripRansRows<true>") {
                    assert!(
                        func.has_mnemonic("vmovntdq"),
                        "Expected VEX `vmovntdq` in streaming `{}`.",
                        func.name,
                    );
                }
            }
        }

        for func in dec.require_matching(
            "dispatch_unsafe_avx512_out_of_line::<UnfilterStripRansRows>",
            2,
            |f| {
                f.name
                    .contains("arch::dispatch_unsafe_avx512_out_of_line::<")
                    && f.name.contains("UnfilterStripRansRows<")
            },
        ) {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert!(
                !func.has_mnemonic("vpgatherdd"),
                "Unexpected `vpgatherdd` in `{}`.",
                func.name,
            );
            if func.name.contains("UnfilterStripRansRows<true>") {
                assert!(
                    func.has_register("%zmm"),
                    "Expected `%zmm` SIMD instructions in `{}`.",
                    func.name,
                );
                assert!(
                    func.has_mnemonic("vmovntdq"),
                    "Expected EVEX/VEX `vmovntdq` in streaming `{}`.",
                    func.name,
                );
            } else {
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }
        }

        for func in dec.find_matching(|f| f.name.contains("strip_rans_decode_channels_avx")) {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert_no_vzeroupper_in_inner_loops(func);
            assert!(
                !func.has_mnemonic("vpgatherdd"),
                "Unexpected `vpgatherdd` in `{}`.",
                func.name,
            );
            if func.name.contains("avx512") {
                assert!(
                    func.has_register("%zmm"),
                    "Expected `%zmm` SIMD instructions in `{}`.",
                    func.name,
                );
            }
        }
    }
}
