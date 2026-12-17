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

//! Structural `objdump` codegen invariants for `wprsd` and `wprsc` hot paths.
//!
//! Guards against silent performance regressions during refactors (missed
//! inlining of per-row SIMD helpers, unexpected stack probes, legacy non-VEX
//! `movntdq` AVX-to-SSE transitions, and AVX-512 masked byte loads/stores
//! inside inner horizontal loops). Tests are `#[ignore]` in debug builds and
//! run against the live `wprsd` and `wprsc` binaries in optimized builds:
//!
//! ```sh
//! cargo test --release --test asm_invariants
//! cargo test --profile release-lto --test asm_invariants
//! RUSTFLAGS="-C target-cpu=x86-64" cargo test --release --test asm_invariants
//! ```
//!
//! ## Manual microarchitecture inspection (`llvm-mca` & Cachegrind)
//!
//! To check port pressure and latency ceilings of a hot inner loop with
//! `llvm-mca`:
//!
//! ```sh
//! objdump -d -C --no-show-raw-insn target/release-lto/wprsd \
//!   | awk '/<.*FilterAosZstdLeaf.*>:/,/^$/' > /tmp/sym.s
//! # Strip addresses/labels from the target loop and wrap it in
//! # `# LLVM-MCA-BEGIN` / `# LLVM-MCA-END`, then simulate:
//! llvm-mca -mcpu=znver3 --bottleneck-analysis --timeline /tmp/loop.s
//! llvm-mca -mcpu=skylake-avx512 -mattr=+vaes --bottleneck-analysis /tmp/loop.s
//! llvm-mca -mcpu=znver4 --bottleneck-analysis /tmp/loop.s
//! ```
//!
//! Known LLVM 19 scheduling-model quirks to verify on hardware before acting on
//! `llvm-mca` reports:
//! - Memory-operand `vpinsrd` on `znver3`/`znver4` is modeled at
//!   `RThroughput = 1.50` (`FP45` saturation), ~3x slower than Zen 3 silicon
//!   (`0.50 cyc/insn`).
//! - `movq` followed by `vmovmskps` on `znver3`/`znver4` can trigger a spurious
//!   cross-iteration move-elimination false dependency when `vmovmskps` writes
//!   a register aliased by the `movq`.
//! - Memory-folded `vpternlogq` on `znver4`/`skylake-avx512` omits
//!   `ReadAdvance` on the folded load operand, over-charging full load+ALU
//!   latency on loop-carried `%zmm` chains.
//!
//! For skid-free D1/LL cache miss and branch-mispredict counts on a benchmark
//! or driver binary, run Valgrind Cachegrind:
//!
//! ```sh
//! valgrind --tool=cachegrind --cache-sim=yes --branch-sim=yes \
//!   --cachegrind-out-file=/tmp/cg.out \
//!   target/release-lto/deps/<bench_binary> <args>
//! cg_annotate --auto=yes /tmp/cg.out
//! ```
//!
//! Cachegrind simulates a simple 2-bit bimodal branch predictor (not a hardware
//! TAGE or loop predictor), so fixed-trip SIMD row loops and alternating
//! ping-pong branches show inflated `Bcm` counts; focus on data-dependent
//! branches and indirect jump-table mispredicts (`Bim`).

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

fn is_two_bool_second_true(name: &str) -> bool {
    name.contains(", true>")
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

    /// Sums immediate `sub $imm, %rsp` allocations in the entry basic block
    /// (before the first branch, call, or return).
    fn prologue_stack_frame_bytes(&self) -> u64 {
        let mut total = 0u64;
        for insn in &self.insns {
            if insn.mnemonic.starts_with('j')
                || insn.mnemonic.starts_with("call")
                || insn.mnemonic.starts_with("ret")
            {
                break;
            }
            if let Some(bytes) = parse_sub_rsp_imm(&insn.mnemonic, &insn.operands) {
                total = total.saturating_add(bytes);
            }
        }
        total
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
                f.name.contains("wprs::filtering::")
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

fn wprsd_asm() -> &'static BinaryAsm {
    static BIN: OnceLock<BinaryAsm> = OnceLock::new();
    BIN.get_or_init(|| BinaryAsm::load("wprsd", env!("CARGO_BIN_EXE_wprsd")))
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
    use super::wprsc_asm;
    use super::wprsd_asm;

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn encode_hot_workers_inlined_and_probe_free() {
        let bin = wprsd_asm();

        // Per-row encode and hash helpers must never outline in `wprsd`.
        bin.assert_no_defined_filtering_symbols(&[
            "bgra_to_subgreen",
            "select_and_filter_row",
            "row_up",
            "row_sub",
            "absorb_row",
            "simd_bytes::diff_and_update_row",
            "simd_bytes::copy_and_scan_row",
            "simd_bytes::is_constant_plane",
        ]);

        let forbidden_leaf_calls = [
            "::row_",
            "bgra_to_subgreen",
            "select_and_filter_row",
            "filter_alpha_from_bgra",
        ];

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        {
            let avx2_leaves =
                bin.require_matching("dispatch_avx2_out_of_line::<FilterAosZstdLeaf>", 2, |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("FilterAosZstdLeaf<")
                });
            for func in avx2_leaves {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(func, &forbidden_leaf_calls);
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }

            #[cfg(not(all(
                target_feature = "vaes",
                target_feature = "avx2",
                target_feature = "aes",
            )))]
            {
                let avx2_active_aes =
                    bin.require_matching("arch::avx2::diff_and_update_active_band_aes", 2, |f| {
                        f.name
                            .contains("arch::avx2::diff_and_update_active_band_aes")
                    });
                for func in avx2_active_aes {
                    assert_no_stack_probes(func);
                    assert_no_forbidden_calls(
                        func,
                        &["diff_and_update_row", "absorb_row", "bytemuck::"],
                    );
                    assert_no_legacy_movntdq(func);
                    assert!(
                        func.has_register("%ymm"),
                        "Expected `%ymm` SIMD instructions in `{}`.",
                        func.name,
                    );
                    assert!(
                        func.has_mnemonic("vaesenc"),
                        "Expected VEX `vaesenc` in `{}`.",
                        func.name,
                    );
                }
            }

            let avx2_active_vaes =
                bin.require_matching("arch::avx2::diff_and_update_active_band_vaes", 2, |f| {
                    f.name
                        .contains("arch::avx2::diff_and_update_active_band_vaes")
                });
            for func in avx2_active_vaes {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &["diff_and_update_row", "absorb_row", "bytemuck::"],
                );
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_register("%ymm") && func.has_mnemonic("vaesenc"),
                    "Expected `%ymm` and `vaesenc` in `{}`.",
                    func.name,
                );
            }

            #[cfg(not(all(
                target_feature = "vaes",
                target_feature = "avx2",
                target_feature = "aes",
            )))]
            {
                let avx2_screen_aes =
                    bin.require_matching("arch::avx2::screen_and_diff_row_band_aes", 2, |f| {
                        f.name.contains("arch::avx2::screen_and_diff_row_band_aes")
                    });
                for func in avx2_screen_aes {
                    assert_no_stack_probes(func);
                    assert_no_forbidden_calls(
                        func,
                        &["diff_and_update_row", "absorb_row", "bytemuck::"],
                    );
                    assert_no_legacy_movntdq(func);
                    assert!(
                        func.has_mnemonic("vaesenc"),
                        "Expected VEX `vaesenc` in `{}`.",
                        func.name,
                    );
                }
            }

            let avx2_screen_vaes =
                bin.require_matching("arch::avx2::screen_and_diff_row_band_vaes256", 2, |f| {
                    f.name
                        .contains("arch::avx2::screen_and_diff_row_band_vaes256")
                });
            for func in avx2_screen_vaes {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &["diff_and_update_row", "absorb_row", "bytemuck::"],
                );
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_register("%ymm") && func.has_mnemonic("vaesenc"),
                    "Expected `%ymm` and `vaesenc` in `{}`.",
                    func.name,
                );
            }

            // Under baseline AVX2 (`x86-64-v3`), `dispatch_unsafe_avx2::<DiffAndUpdateWorker>`
            // inlines into `phase_a::diff_and_update_worker` or `snapshot_incremental_frame_impl`;
            // under portable `x86-64` it stays out-of-line. Verify whichever symbol holds the worker loop.
            let avx2_workers = bin.find_matching(|f| {
                f.name.contains("arch::dispatch_unsafe_avx2::<")
                    && f.name.contains("DiffAndUpdateWorker<")
            });
            if avx2_workers.is_empty() {
                let inlined_workers = bin.require_matching(
                    "phase_a::diff_and_update_worker or snapshot_incremental_frame_impl worker closure",
                    1,
                    |f| {
                        f.name
                            .contains("filtering::phase_a::diff_and_update_worker")
                            || (f.name.contains("snapshot_incremental_frame_impl")
                                && f.calls
                                    .iter()
                                    .any(|c| c.target.contains("try_overwrite_full_band")))
                    },
                );
                for func in inlined_workers {
                    assert_no_stack_probes(func);
                    assert_no_forbidden_calls(
                        func,
                        &[
                            "diff_and_update_row_impl",
                            "simd_bytes::diff_and_update_row",
                        ],
                    );
                    assert_no_legacy_movntdq(func);
                }
            } else {
                for func in avx2_workers {
                    assert_no_stack_probes(func);
                    assert_no_forbidden_calls(
                        func,
                        &[
                            "diff_and_update_row_impl",
                            "simd_bytes::diff_and_update_row",
                        ],
                    );
                    assert_no_legacy_movntdq(func);
                    assert!(
                        func.has_register("%ymm"),
                        "Expected `%ymm` SIMD instructions in `{}`.",
                        func.name,
                    );
                }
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
                assert!(
                    func.has_register("%ymm") && func.has_mnemonic("vmovntdq"),
                    "Expected `%ymm` and `vmovntdq` in `{}`.",
                    func.name,
                );
            }

            let avx2_detect = bin.require_matching(
                "dispatch_avx2_out_of_line::<DetectCopyRectsInBand>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("DetectCopyRectsInBand<")
                },
            );
            for func in avx2_detect {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert!(
                    func.calls
                        .iter()
                        .any(|c| c.target.contains("detect_copy_rects_after_tier0_impl")),
                    "Expected cold out-of-line `detect_copy_rects_after_tier0_impl` call in `{}`.",
                    func.name,
                );
            }
        }

        let avx512_leaves =
            bin.require_matching("dispatch_avx512_out_of_line::<FilterAosZstdLeaf>", 2, |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("FilterAosZstdLeaf<")
            });
        for func in avx512_leaves {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &forbidden_leaf_calls);
            assert_no_legacy_movntdq(func);
            assert_no_masked_vmovdqu8_in_inner_loops(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
        }

        #[cfg(not(all(
            target_feature = "vaes",
            target_feature = "avx2",
            target_feature = "aes",
        )))]
        {
            let avx512_active_aes =
                bin.require_matching("arch::avx512::diff_and_update_active_band_aes", 2, |f| {
                    f.name
                        .contains("arch::avx512::diff_and_update_active_band_aes")
                });
            for func in avx512_active_aes {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &["diff_and_update_row", "absorb_row", "bytemuck::"],
                );
                assert_no_legacy_movntdq(func);
                assert_no_masked_vmovdqu8_in_inner_loops(func);
                assert!(
                    func.has_register("%zmm") && func.has_mnemonic("vaesenc"),
                    "Expected `%zmm` and `vaesenc` in `{}`.",
                    func.name,
                );
            }
        }

        let avx512_active_vaes =
            bin.require_matching("arch::avx512::diff_and_update_active_band_vaes", 2, |f| {
                f.name
                    .contains("arch::avx512::diff_and_update_active_band_vaes")
            });
        for func in avx512_active_vaes {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &["diff_and_update_row", "absorb_row", "bytemuck::"]);
            assert_no_legacy_movntdq(func);
            assert_no_masked_vmovdqu8_in_inner_loops(func);
            assert!(
                func.has_register("%zmm")
                    && func.has_register("%ymm")
                    && func.has_mnemonic("vaesenc"),
                "Expected `%zmm`, `%ymm`, and `vaesenc` in `{}`.",
                func.name,
            );
        }

        #[cfg(not(all(
            target_feature = "vaes",
            target_feature = "avx2",
            target_feature = "aes",
        )))]
        {
            let avx512_screen_aes =
                bin.require_matching("arch::avx512::screen_and_diff_row_band_aes", 2, |f| {
                    f.name
                        .contains("arch::avx512::screen_and_diff_row_band_aes")
                });
            for func in avx512_screen_aes {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &["diff_and_update_row", "absorb_row", "bytemuck::"],
                );
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_mnemonic("vaesenc"),
                    "Expected VEX `vaesenc` in `{}`.",
                    func.name,
                );
            }
        }

        let avx512_screen_vaes =
            bin.require_matching("arch::avx512::screen_and_diff_row_band_vaes256", 2, |f| {
                f.name
                    .contains("arch::avx512::screen_and_diff_row_band_vaes256")
            });
        for func in avx512_screen_vaes {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &["diff_and_update_row", "absorb_row", "bytemuck::"]);
            assert_no_legacy_movntdq(func);
            assert!(
                func.has_register("%ymm") && func.has_mnemonic("vaesenc"),
                "Expected `%ymm` and `vaesenc` in `{}`.",
                func.name,
            );
        }

        let avx512_workers =
            bin.require_matching("dispatch_unsafe_avx512::<DiffAndUpdateWorker>", 2, |f| {
                f.name.contains("arch::dispatch_unsafe_avx512::<")
                    && f.name.contains("DiffAndUpdateWorker<")
            });
        for func in avx512_workers {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(
                func,
                &[
                    "diff_and_update_row_impl",
                    "simd_bytes::diff_and_update_row",
                ],
            );
            assert_no_legacy_movntdq(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
        }

        // `overwrite_and_hash_band_row_major` is inlined into `try_overwrite_full_band`.
        let overwrite_bands = bin.require_matching("try_overwrite_full_band", 2, |f| {
            f.name
                .contains("wprs::filtering::phase_a::try_overwrite_full_band")
                || f.name.contains("overwrite_and_hash_band_row_major")
        });
        for func in overwrite_bands {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &["diff_and_update_row"]);
            assert_no_legacy_movntdq(func);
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
            assert!(
                func.has_register("%zmm") && func.has_mnemonic("vmovntdq"),
                "Expected `%zmm` and `vmovntdq` in `{}`.",
                func.name,
            );
        }

        let avx512_detect = bin.require_matching(
            "dispatch_avx512_out_of_line::<DetectCopyRectsInBand>",
            2,
            |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("DetectCopyRectsInBand<")
            },
        );
        for func in avx512_detect {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert!(
                func.calls
                    .iter()
                    .any(|c| c.target.contains("detect_copy_rects_after_tier0_impl")),
                "Expected cold out-of-line `detect_copy_rects_after_tier0_impl` call in `{}`.",
                func.name,
            );
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn misra_gries_pass1_avx2_invariants() {
        let bin = wprsd_asm();
        let finishers =
            bin.require_matching("ColorTable::finish_misra_gries_from_counts", 1, |f| {
                f.name.contains("finish_misra_gries_from_counts")
            });
        let pass1_out_of_line = bin.find_matching(|f| f.name.contains("palette::mg_avx2::pass1"));
        let dispatch_trampolines = bin.find_matching(|f| {
            f.name.contains("arch::dispatch_unsafe_avx") && f.name.contains("MisraGriesPass1")
        });

        for func in finishers
            .iter()
            .chain(pass1_out_of_line.iter())
            .chain(dispatch_trampolines.iter())
        {
            assert_no_stack_probes(func);
            let blends = func.matching_insns(|insn| insn.mnemonic == "vpblendvb");
            assert!(
                blends.is_empty(),
                "Unexpected `vpblendvb` in `{}` (breaks zero-spill 16-lane Misra-Gries Pass 1):\n  {}",
                func.name,
                blends.join("\n  "),
            );
        }

        // `mg_avx2::pass1` is either shared out-of-line or inlined into the
        // AVX2 dispatcher / `finish_misra_gries_from_counts`. Verify whichever
        // symbols hold the AVX2 Pass 1 loop.
        let simd_holders = if !pass1_out_of_line.is_empty() {
            &pass1_out_of_line
        } else if !dispatch_trampolines.is_empty() {
            &dispatch_trampolines
        } else {
            &finishers
        };
        for func in simd_holders {
            assert_no_forbidden_calls(func, &["wprs::filtering::"]);
            assert!(
                func.has_register("%ymm"),
                "Expected `%ymm` AVX2 instructions in `{}`.",
                func.name,
            );
        }
    }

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
                if super::is_two_bool_first_true(&func.name) {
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
                assert_no_forbidden_calls(func, &["wprs::filtering::"]);
                assert_no_legacy_movntdq(func);
            }

            let avx2_workers = bin.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<UnfilterTilesWorker>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("UnfilterTilesWorker<")
                },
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
                assert_no_forbidden_calls(func, &["wprs::filtering::"]);
                assert_no_legacy_movntdq(func);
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
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
                if super::is_two_bool_first_true(&func.name) {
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
            assert_no_forbidden_calls(func, &["wprs::filtering::"]);
            assert_no_legacy_movntdq(func);
            assert_no_masked_vmovdqu8_in_inner_loops(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
            if super::is_two_bool_first_true(&func.name) {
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
        for func in avx512_workers {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(
                func,
                &["::row_", "subgreen_bgr3_to_bgra", "merge_bgrx_alpha_row"],
            );
            assert_no_legacy_movntdq(func);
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
            assert_no_forbidden_calls(func, &["wprs::filtering::"]);
            assert_no_legacy_movntdq(func);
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
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
            if super::is_two_bool_first_true(&func.name) {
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
            assert!(
                func.has_register("%zmm") && func.has_mnemonic("vmovntdq"),
                "Expected `%zmm` and `vmovntdq` in `{}`.",
                func.name,
            );
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn tile_hash_aes_and_vaes_invariants() {
        let bin = wprsd_asm();

        // Leaf/band kernels that must have zero calls into `wprs::filtering::`.
        let zero_call_kernels = [
            "copy_and_absorb_band_rows",
            "hash_rect_only_raw",
            "hash_rect_solid_candidate",
            "copy_and_hash_solid_candidate",
            "copy_and_hash_with_overlap_solid_candidate",
            "start_row_hasher_from_shadow",
            "finish_band_hashers",
            "combine_quad_hashes",
        ];

        // --- AES-NI (`tile_hash::x86_aes`, AEGIS-128L) ---
        #[cfg(not(all(
            target_feature = "vaes",
            target_feature = "avx2",
            target_feature = "aes",
        )))]
        {
            let aes_syms = bin.require_matching("tile_hash::x86_aes::*", 12, |f| {
                f.name.contains("tile_hash::x86_aes::")
            });
            let aes_nt_bands = bin.require_matching(
                "tile_hash::x86_aes::copy_and_absorb_band_rows::<_, true>",
                2,
                |f| {
                    f.name
                        .contains("tile_hash::x86_aes::copy_and_absorb_band_rows")
                        && super::is_two_bool_second_true(&f.name)
                },
            );
            for func in &aes_syms {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &[
                        "absorb_row",
                        "init_state",
                        "finalize",
                        "aegis128l_step",
                        "load_init_state",
                        "load_hasher_state",
                        "store_hasher_state",
                        "xmm_all_opaque",
                        "bytemuck::",
                    ],
                );
                if zero_call_kernels.iter().any(|k| func.name.contains(k)) {
                    assert_no_forbidden_calls(func, &["wprs::filtering::"]);
                }
                #[cfg(target_feature = "avx")]
                {
                    assert!(
                        func.has_mnemonic("vaesenc"),
                        "Expected VEX `vaesenc` in `{}` under baseline AVX.",
                        func.name,
                    );
                    assert_no_legacy_movntdq(func);
                }
                #[cfg(not(target_feature = "avx"))]
                {
                    assert!(
                        func.has_mnemonic("aesenc") || func.has_mnemonic("vaesenc"),
                        "Expected `aesenc` or `vaesenc` in `{}`.",
                        func.name,
                    );
                }
            }
            for func in aes_nt_bands {
                #[cfg(target_feature = "avx")]
                assert!(
                    func.has_mnemonic("vmovntdq"),
                    "Expected VEX `vmovntdq` in `{}` under baseline AVX.",
                    func.name,
                );
                #[cfg(not(target_feature = "avx"))]
                assert!(
                    func.has_mnemonic("movntdq")
                        && !func.has_register("%ymm")
                        && !func.has_register("%zmm"),
                    "Expected clean SSE `movntdq` (with no live `%ymm`/`%zmm`) in `{}` on portable x86-64.",
                    func.name,
                );
            }
        }

        // --- VAES-256 (`tile_hash::x86_vaes256`, AEGIS-128X2) ---
        let vaes_syms = bin.require_matching("tile_hash::x86_vaes256::*", 11, |f| {
            f.name.contains("tile_hash::x86_vaes256::")
        });
        let vaes_nt_bands = bin.require_matching(
            "tile_hash::x86_vaes256::copy_and_absorb_band_rows::<_, true>",
            2,
            |f| {
                f.name
                    .contains("tile_hash::x86_vaes256::copy_and_absorb_band_rows")
                    && super::is_two_bool_second_true(&f.name)
            },
        );
        for func in &vaes_syms {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(
                func,
                &[
                    "absorb_row",
                    "init_state",
                    "finalize",
                    "aegis128x2_step",
                    "aegis128l_step",
                    "load_init_state",
                    "load_hasher_state",
                    "store_hasher_state",
                    "ymm_all_opaque",
                    "bytemuck::",
                ],
            );
            if zero_call_kernels.iter().any(|k| func.name.contains(k)) {
                assert_no_forbidden_calls(func, &["wprs::filtering::"]);
            }
            assert!(
                func.has_mnemonic("vaesenc") && func.has_register("%ymm"),
                "Expected `vaesenc` and `%ymm` in `{}`.",
                func.name,
            );
            // Must never emit legacy non-VEX `movntdq` even on portable `x86-64`
            // builds (prevents AVX-512 <-> SSE transition stalls with live ZMMs).
            assert_no_legacy_movntdq(func);
        }
        for func in vaes_nt_bands {
            assert!(
                func.has_mnemonic("vmovntdq"),
                "Expected EVEX/VEX `vmovntdq` in `{}`.",
                func.name,
            );
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn try_encode_2d_stack_frame_ceiling() {
        const MAX_FRAME_BYTES: u64 = 128;

        let bin = wprsd_asm();
        let funcs = bin.require_matching("PaletteScratch::try_encode_2d", 2, |f| {
            f.name.contains("PaletteScratch>::try_encode_2d")
        });
        for func in funcs {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(func, &["wprs::filtering::"]);
            let frame_bytes = func.prologue_stack_frame_bytes();
            assert!(
                frame_bytes <= MAX_FRAME_BYTES,
                "Stack frame for `{}` grew to {frame_bytes} B (ceiling {MAX_FRAME_BYTES} B; prevents regression to the old 672 B spilling frame).",
                func.name,
            );
        }
    }

    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn band_reprow_simd_and_streaming_invariants() {
        let enc = wprsd_asm();
        let dec = wprsc_asm();

        // Per-row `Sel_S8` and `rows_eq_rgb` helpers must never outline.
        enc.assert_no_defined_filtering_symbols(&["scan_sel_s8_row_pair", "rows_eq_rgb"]);

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        {
            for func in enc.require_matching("dispatch_avx2_out_of_line::<IsSelS8Text>", 1, |f| {
                f.name.contains("arch::dispatch_avx2_out_of_line::<")
                    && f.name.contains("IsSelS8Text")
            }) {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }

            for func in enc.require_matching(
                "dispatch_avx2_out_of_line::<FilterBandRepRowLeaf>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("FilterBandRepRowLeaf<")
                },
            ) {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }

            for func in enc.require_matching(
                "dispatch_avx2_out_of_line::<FilterBandRepRowDictLeaf>",
                2,
                |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("FilterBandRepRowDictLeaf<")
                },
            ) {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }

            for func in dec.require_matching(
                "dispatch_unsafe_avx2_out_of_line::<UnfilterBandRepRowRows>",
                4,
                |f| {
                    f.name.contains("arch::dispatch_unsafe_avx2_out_of_line::<")
                        && f.name.contains("UnfilterBandRepRowRows<")
                },
            ) {
                assert_no_stack_probes(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
                if super::is_two_bool_first_true(&func.name) {
                    assert!(
                        func.has_mnemonic("vmovntdq"),
                        "Expected VEX `vmovntdq` in streaming `{}`.",
                        func.name,
                    );
                    let bad_loop_nt: Vec<&str> = func
                        .true_innermost_call_free_loop_insns()
                        .into_iter()
                        .filter(|insn| insn.mnemonic == "movntdq")
                        .map(|insn| insn.line.as_str())
                        .collect();
                    assert!(
                        bad_loop_nt.is_empty(),
                        "Legacy `movntdq` inside inner loop of `{}`:\n  {}",
                        func.name,
                        bad_loop_nt.join("\n  "),
                    );
                } else {
                    assert_no_legacy_movntdq(func);
                }
            }

            for func in
                enc.find_matching(|f| f.name.contains("arch::avx2::encode_sc_band_subtmpl_impl"))
            {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
                // Guard against loop-idiom `memset`/`memcpy` + `vzeroupper`
                // regressions on active-column padding and output copies.
                assert_no_forbidden_calls(func, &["memset", "memcpy"]);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }

            for func in
                dec.find_matching(|f| f.name.contains("arch::avx2::decode_sc_band_subtmpl_impl"))
            {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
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

        for func in enc.require_matching("dispatch_avx512_out_of_line::<IsSelS8Text>", 1, |f| {
            f.name.contains("arch::dispatch_avx512_out_of_line::<")
                && f.name.contains("IsSelS8Text")
        }) {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
        }

        for func in enc.require_matching(
            "dispatch_avx512_out_of_line::<FilterBandRepRowLeaf>",
            2,
            |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("FilterBandRepRowLeaf<")
            },
        ) {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
        }

        for func in enc.require_matching(
            "dispatch_avx512_out_of_line::<FilterBandRepRowDictLeaf>",
            2,
            |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("FilterBandRepRowDictLeaf<")
            },
        ) {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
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
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
            if super::is_two_bool_first_true(&func.name) {
                assert!(
                    func.has_mnemonic("vmovntdq"),
                    "Expected EVEX/VEX `vmovntdq` in streaming `{}`.",
                    func.name,
                );
            }
        }

        for func in
            enc.find_matching(|f| f.name.contains("arch::avx512::encode_sc_band_subtmpl_impl"))
        {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert_no_forbidden_calls(func, &["memset", "memcpy"]);
            assert!(
                func.has_register("%ymm"),
                "Expected `%ymm` SIMD instructions in `{}`.",
                func.name,
            );
        }

        for func in
            dec.find_matching(|f| f.name.contains("arch::avx512::decode_sc_band_subtmpl_impl"))
        {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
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
    fn strip_rans_simd_and_streaming_invariants() {
        let enc = wprsd_asm();
        let dec = wprsc_asm();

        #[cfg(not(all(
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
        )))]
        {
            for func in enc.require_matching(
                "dispatch_avx2_out_of_line::<PreProbeStripRansRows>",
                1,
                |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("PreProbeStripRansRows")
                },
            ) {
                assert_no_stack_probes(func);
                assert_no_forbidden_calls(
                    func,
                    &["::row_", "bgra_to_subgreen", "select_and_filter_row"],
                );
                assert_no_legacy_movntdq(func);
                assert!(
                    func.has_register("%ymm"),
                    "Expected `%ymm` SIMD instructions in `{}`.",
                    func.name,
                );
            }

            for func in
                enc.require_matching("dispatch_avx2_out_of_line::<EncodeStripRansData>", 1, |f| {
                    f.name.contains("arch::dispatch_avx2_out_of_line::<")
                        && f.name.contains("EncodeStripRansData")
                })
            {
                assert_no_stack_probes(func);
                assert_no_legacy_movntdq(func);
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
            }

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

        for func in enc.require_matching(
            "dispatch_avx512_out_of_line::<PreProbeStripRansRows>",
            1,
            |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("PreProbeStripRansRows")
            },
        ) {
            assert_no_stack_probes(func);
            assert_no_forbidden_calls(
                func,
                &["::row_", "bgra_to_subgreen", "select_and_filter_row"],
            );
            assert_no_legacy_movntdq(func);
            assert_no_masked_vmovdqu8_in_inner_loops(func);
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
        }

        for func in enc.require_matching(
            "dispatch_avx512_out_of_line::<EncodeStripRansData>",
            1,
            |f| {
                f.name.contains("arch::dispatch_avx512_out_of_line::<")
                    && f.name.contains("EncodeStripRansData")
            },
        ) {
            assert_no_stack_probes(func);
            assert_no_legacy_movntdq(func);
            assert!(
                !func.has_mnemonic("vpgatherdd"),
                "Unexpected `vpgatherdd` in `{}`.",
                func.name,
            );
            assert!(
                func.has_register("%zmm"),
                "Expected `%zmm` SIMD instructions in `{}`.",
                func.name,
            );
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
            assert!(
                !func.has_mnemonic("vpgatherdd"),
                "Unexpected `vpgatherdd` in `{}`.",
                func.name,
            );
            if func.name.contains("UnfilterStripRansRows<true>") {
                assert!(
                    func.has_register("%zmm"),
                    "Expected `%zmm` SIMD instructions in streaming `{}`.",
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
