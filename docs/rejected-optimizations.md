# Rejected and Unattempted Optimizations

This ledger records plausible performance, compression, and memory
optimizations that were either benchmarked and rejected or intentionally skipped
due to a low expected ceiling or unfavorable complexity tradeoff. Update it
whenever a future optimization is evaluated and turned down so later work does
not repeat the same dead ends.

All empirical codec and pipeline measurements below were run on `release-lto`
builds (`-C target-cpu=x86-64-v3`, alignment-controlled with
`-align-all-functions=6`, both multithreaded up to 16C/16D (earlier runs used
16C/8D) and 1T `tcache=0`) across real desktop screenshots, incremental
UI/scroll/tab-switch sequences, and synthetic stress workloads.

## Evaluated and Rejected

### Global Zstd compression levels, strategies, LDM, and larger hash tables

Evaluated changing the global Zstd configuration away from level 1 with
`CParameter::MinMatch(7)` (`L-3`, `L-1`, `L2`–`L9`, `dfast`, long-distance
matching `LDM`, and `hashLog` 15/17).

Rejected because negative levels (`L-3`, `L-1`) default-disable Huffman literal
coding and bloat wire size by `+28.9%` to `+41.5%`. Even with explicit
`ZSTD_c_literalCompressionMode = ZSTD_lcm_huffman`, applying level `-2`
universally bloats non-AoS classes (`+3.78%` real / `+29.68%` synthetic
`1/2/4-bpp` palette, `+3.51%` real `8-bpp` palette, `+1.69%` to `+10.80%` wire
and `+10.2%` to `+21.5%` encode/decode slowdown on non-constant alpha, and
`+2.24%` dormant shadow RAM); only 3-byte AoS BGR tiles benefit from level `-2`
with Huffman literals (`stepSize = 3` matching BGR stride and L1d-resident
`hashLog = 13`). On AoS BGR tiles, `L-3` and `L-4` still bloat real UI/IDE
wire (`+1.43%` to `+2.14%`), `L-1` keeps `stepSize = 2`, explicit `hashLog = 12`
bloats warm diffs (`+0.74%` to `+0.80%`), and `MinMatch < 7` (`4`/`5`/`6`)
regresses both wire and speed across AoS (`+0.86%` to `+6.80%` wire, `+3.9%` to
`+22.9%` decode), `8-bpp` palette (`+0.24%` to `+2.90%` wire), and alpha
(`+0.99%` to `+19.09%` wire). Literal-only Huffman
(`ZSTD_compressSequencesAndLiterals`) was also rejected on non-constant alpha
(`+114.6%` to `+2299.7%` wire, oracle `-0.001%`) and `8-bpp` palette (`+451.5%`
real wire, oracle `0.000%`, `1/1,808` tiles). Levels `2`–`5` regress both wire
size (`+2.1%` to `+4.1%`) and encode speed (`1.6x`–`3.8x` slower) because Zstd
drops `minMatch` from `6` to `5`/`4` and emits false-economy short matches on
peaked image residuals. `L6` and `L9` cost `4.7x`–`6.3x` encode CPU for `-0.3%`
to `-5.3%` wire; `LDM` costs `+70%` encode CPU for `-1.9%` wire; `hashLog`
`15`/`17` slows encode `+15%` with `+0.1%` wire.

### OpenZL replacing Zstd L1 `MinMatch(7)`

Evaluated OpenZL v0.3 (`ZL_GRAPH_LZ` with AVX2 PivCo Huffman) as a drop-in
replacement for Zstd level 1 + `MinMatch(7)`.

Rejected because OpenZL lost on wire size (`+4.5%` on 4K, `+9.2%` on web
screenshots, `+33.7%` on palette tiles, `+11%`–`+28%` on cropped tiles), encode
speed, and end-to-end latency even at infinite bandwidth (`6.37` vs `6.19 ms` on
4K), while adding `+3.37 MiB` to binary size.

### Small and cropped tile Zstd batching (and lowering `MIN_SIZE_TO_COMPRESS`)

Evaluated concatenating small uncached tiles or `Split` quadrants into shared
Zstd streams to amortize per-tile frame headers, and lowering
`MIN_SIZE_TO_COMPRESS` from `512` to `64` bytes.

Rejected because measured RFC 8878 per-stream overhead is only `41.4 B` (mean
Huffman tree `28.4 B`; `ContentSizeFlag(false)` saves `1 B/stream`). Sharing
128 KiB Zstd blocks across heterogeneous tiles degrades Huffman coding and
bloats cropped AoS (`-3.1%` to `-3.6%`) and scroll strips (`-1.8%` to `-2.2%`).
Intra-tile `Split` batching saved `0.0%`–`0.6%` (`+1.3`–`2.2 KB/frame`), and
parallel 32 KiB worker chunks on non-tiled real desktop workloads saved
`< 0.4 KB/frame` on web, scroll, popup, and typing (`+1.8%`–`+5.6%` on unique
4K code-editor text, where quadrant seam merging already merges adjacent strips
with zero wire complexity). Lowering `MIN_SIZE_TO_COMPRESS` to `64` B saved
`155.7 B/tile` on `65..=512 B` tiles at `2.64 us/tile` (`472 Mbps` breakeven),
saved zero TCP packets on typing/cursor frames, and added `+37%`–`+40%` to
`8`–`20 us` tiny decode frames.

### Byte-aligned 8-bpp palette indices and palette sorting

Evaluated dropping `1/2/4-bpp` bit packing in favor of byte-aligned 8-bpp
palette indices, and sorting palette entries (by luminance, `(G, R, B)`,
frequency, or packed `u32`) before Zstd.

Rejected both. Byte-aligned 8-bpp regressed wire size (`+92.2%` 1-bpp, `+78.8%`
2-bpp, `+3.1%` real / `+29.5%` synthetic 4-bpp; `+31.6%` on cursor frames),
encode CPU (`+45.7%` avg across `<= 16`-color tiles), and decode CPU (`+116.3%`
avg) because feeding Zstd `2x`–`8x` more bytes outweighs `< 1 us/tile` SIMD
packing. Palette sorting alone saved `-0.00%` to `-0.06%` on real palette wire
(`10`–`34 B/frame`; frequency sorting bloated `+0.04%`) because any permutation
is a bijection preserving exact LZ77 matches, while 256-color LUT remapping
added `+19.4 us/tile` (`+56%` of 8-bpp Zstd encode time).

### 2D pre-filtering on `Palette` tiles

Evaluated 20 spatial and RLE pre-filters (row/column XOR, SUB, PackBits,
transpose, luminance-sorted deltas) plus per-16-row adaptive filtering on
`1/2/4/8-bpp` palette tiles before Zstd.

Rejected because across 21 real desktop workloads (100 frames, 2,855 palette
tiles = `7.89%` of total wire), even an unreachable zero-cost 20-filter +
adaptive-strip oracle saved only `-0.85%` of total wire, with `60%`–`63%` coming
from a single retro pixel-art page and three 8-bit grayscale photos. Across the
other 13 real web pages, the oracle saved `-0.29%` Lossless / `-0.78%` Hybrid,
and only `-0.10%` on anti-aliased 4K code-editor text (where Zstd L1
`MinMatch(7)` already captures horizontal glyph runs). Cheap selectors saved
`-0.05%` to `-0.36%` total wire while adding `+3`–`28 us/tile` encode and
`+1`–`4 us/tile` decode latency. Unconditional `1/2/4-bpp` `UpXor` cut
`<= 16`-color tiles `-28%` to `-55%`, but `<= 16`-color tiles are only `0.21%`
of total desktop wire (`-0.070%` / `-394 B/frame` saved) while slowing synthetic
`1/4-bpp` tiles.

### ClearCodec / MRC, sub-block palettes, `Split 128x128`, and Palette+Escape

Evaluated lossless text-tile coding via `16x16` `(bg, fg, coverage)` MRC
decomposition, `16/32/64`-color sub-block palettes, zero-wire `Split 128x128`
quadrant palette rescue on `> 256`-color lossless tiles, and global 255-color
Palette+Escape across real screenshots plus dedicated grayscale-AA and RGB
subpixel LCD 4K corpora.

Rejected all four. ClearCodec/MRC bloated RGB subpixel LCD text (`+8.3%` to
`+61.1%`) and real web frames (`+9.7%` to `+28.4%`) at `4.3x`–`4.9x` slower
encode / `2.0x`–`4.1x` slower decode. Sub-block local palettes bloated every
workload (`+3.1%` to `+26.1%`, oracle `< 0.8%`) at `2.4x`–`3.3x` slower encode.
Zero-wire `Split 128x128` bloated under every non-oracle rule (`+0.6%` to
`+12.7%`; oracle `-1.3%` web, `-0.0%` to `-0.1%` IDE). Global 255-color
Palette+Escape cut grayscale-AA text (`-19%` to `-27%` on Sublime/HN, `-3.4%`
Lossless / `-5.7%` Hybrid web average), but regressed encode CPU `+25%` to
`+129%` (zero-rescan continuation still regressed encode CPU `+5%` to `+50%`
while dropping web savings to `-1.5%` / `-2.6%` and saving `0.0%` on RGB
subpixel LCD text) while adding a new wire variant.

### Inline `<= 64 B` row predictors in `LeafPayload::AosZstd`

Evaluated storing `AosZstd` row predictor masks inline (`[u8; 64]`/`[u8; 32]`)
or packed into the color buffer to avoid a `64 B` `Vec<u8>` allocation per tile.

Rejected because `135` `calloc(64)+free` calls per 4K frame cost `< 0.25 us`
wall time (`< 0.01%`). Inline arrays inflated `CompressedTile` (`96 -> 112/144`
B) and regressed `Hybrid`, `Palette`, and `AosZstd`, while packing predictors
into the color payload (`96 -> 72 B`) yielded `<= 0.5%` noise for added framing
and decoding complexity.

### Explicit `MADV_HUGEPAGE`, hugepage slabs, and 4K-aliasing stagger

Evaluated calling `madvise(MADV_HUGEPAGE)` on `ShadowBuffer`, backing
`ClientTileCache` with 2 MiB hugepage slabs, and staggering per-worker scratch
buffers to avoid 4K cache-set aliasing.

Rejected because on Linux with `THP=[always]`, 4K `ShadowBuffer` already
receives 100% 2 MiB `AnonHugePages` (`30,720 kB`), and explicit `MADV_HUGEPAGE`
split the VMA and regressed encode `+3.4%` to `+7.4%`. Every custom cache slab
variant regressed under glibc (`mmap`/`munmap` `+75.6%` to `+100.9%` cold/refill
decode; 2 MiB `std::alloc` fragmented `brk` and regressed 1T encode `+12.7%` to
`+15.2%`; 4 MiB chunks regressed churn `+10.8%` / web `+7.2%`). 4K-aliasing
stagger gave no scratch-buffer gain and regressed Hybrid decode `+2.1%` to
`+6.2%`.

### Bounded `CompressedTile` and payload `Vec<u8>` buffer pools

Evaluated recycling tile payload `Vec<u8>` buffers across encode workers
(`wprsd` direct-compress into pooled `Vec`) and across `read_loop` -> decode
workers (`wprsc`).

Rejected because `perf` showed `_int_malloc`+`_int_free` are only `~0.25%` of
streaming CPU with zero steady-state `mmap`/`munmap` syscalls (glibc thread
arenas already absorb payloads). Server-side pooling rotated L2-cold cross-CCX
`66`–`401 KiB` buffers into Zstd/TurboJPEG instead of private L2-hot
`zstd_scratch`, regressing MT and adding `+14`–`16 MiB` RSS. Client-side pooling
saved `0.33 ms/frame` on `read_loop` off the critical path behind 8 decode
workers while inflating `brk` (`72 -> 165`), RSS (`+2`–`5 MiB`), 1T `tcache=0`
(`+0.3%` to `+5.0%`), and MT (`+2.7%` to `+4.6%`).

### Zero-allocation `O(N)` fast path in `validate_tile_rects`

Evaluated a specialized sorted/grid-aligned `O(N)` disjointness fast path ahead
of the sweep-line validator in `crates/speshka/src/format.rs`.

Rejected because despite a `13.5x`–`18.3x` isolated microbenchmark speedup,
per-frame savings were only `0.13 us/frame` (typing), `1.0`–`1.5 us/frame`
(scroll/popup), `5.7`–`7.2 us/frame` (full 4K / web), and `39.9 us/frame`
(540-tile split), disappearing under `-align-all-functions=6` alignment control
(`-0.9%` to `+0.1%`). Not worth `+192/-8` production lines on the `unsafe`-write
soundness boundary.

### Full cross-frame scratch reuse in `ShardingCompressor`/`Decompressor`

Evaluated hoisting all per-frame scan/plan vectors onto `ShardingCompressor` and
`ShardingDecompressor`, switching `tile_rects` to `Arc<[TileRect]>`, and
stack-allocating the former `DecodeCacheCtx::put_claimed` array with 64 B
alignment padding.

Rejected because driving per-frame scratch allocations down to `0 ops / 0 B` on
static/typing frames moved alignment-controlled E2E latency by `0`–`7 us/frame`
(`< 1%`) while embedding a `DecodeScratch` struct inline caused repeatable MT
false-sharing decode regressions (`+3.7%` to `+6.8%`). Only the two
zero-complexity simplifications (borrowing `&[RowBand]` in
`plan_incremental_scan` and dropping a redundant `tile_rects.clone()`) were
kept.

### Lazy per-worker scratch buffers and Zstd contexts

Evaluated deferring allocation of per-worker `CompressorWorkerState`,
`DecompressorWorkerState`, and `PaletteScratch` heap buffers until first tile
use.

Rejected because at `16C/8D`, idle/typing `VmRSS` dropped `-4.5` to `-5.0 MiB`
and one-time startup saved `0.31 ms`, but after a single 4K frame RSS flipped
higher (`+0.81` to `+1.81 MiB`) from per-thread glibc arena fragmentation, and
steady-state latency was flat in MT (`-0.49%` E / `-0.20%` D / `+0.65%` E2E) and
slower in 1T (`+0.96%` E / `+0.37%` D, `+6.5%` on `pal_4k_8bpp_256c` decode) for
`+266/-84` lines across 3 files.

### Alternative global allocators (`mimalloc`, `jemalloc`, `rpmalloc`, etc.)

Evaluated replacing glibc `ptmalloc2` + `malloc_trim(0)` with Rust
`#[global_allocator]` crates and C+Rust `LD_PRELOAD`/override builds.

Rejected because every alternative severely regressed dormant-shadow RSS
(`14.8 MiB` glibc vs `49.7`–`819.5 MiB`) and active-session RSS (`740 MiB` glibc
vs `775`–`1,286 MiB`) even with native purge and `decay=0`. Lacking `mremap` and
issuing `6x`–`25x` more `madvise` calls caused repeatable `0/11`-win regressions
on large buffers (`+8.9%` `mimalloc`, `+22.2%` `jemalloc`, `+38.5%` `rpmalloc`,
`+35.7%` `snmalloc`), 1T decode regressed (`+0.52%` to `+0.83%`), binaries grew
`+171 KiB` to `+2.6 MiB`, and `#[global_allocator]` conflicts with
`tracy-allocator`.

### PGO, cross-language LTO, static LLVM alignment, and `cold_path()`

Evaluated Rust IR PGO, GCC C-PGO, Rust+C PGO, Clang cross-language LTO and GCC
`-march=x86-64-v3` on `zstd-sys`, static LLVM function/block/loop alignment
flags, and `std::hint::cold_path()`.

Rejected all levers. `zstd-sys` already compiles with GCC `-O3`,
`DYNAMIC_BMI2=1`, and hand-written BMI2 assembly (`huf_decompress_amd64.S`),
accounting for `~43%` of streaming CPU samples, while hot Rust kernels are
already branchless SIMD compiled with fat LTO, `codegen-units = 1`, and
`panic = "abort"`. `zstd/fat-lto` fails to link with GCC + `rust-lld`; Clang-19
and Rust+C xLTO regressed decode `+2.2%` to `+5.0%` (up to `+14.4%`); GCC
`-march=x86-64-v3` gained `< 1%` (`-0.74%` MT E / `-0.01%` D) for `+9.4%`
`.text` bloat and cannot be coupled to `RUSTFLAGS` in `.cargo/config.toml`
without breaking portable builds. All four static LLVM alignment combinations
regressed 48-workload encode in both MT and 1T while bloating `.text` up to
`+27%`–`+44%`. Out-of-sample Rust PGO gained `< 1%` MT and regressed unseen 1T
encode (`+0.27%`) and full-corpus streaming E2E (`+0.96%` MT / `+0.70%` 1T),
while GCC C-PGO and Rust+C PGO overfit seen workloads and regressed unseen E2E
(`+2.04%`). `std::hint::cold_path()` produced zero instruction diff on error
paths and no repeatable win on non-error branches.

### MozJPEG tables, raw 3-table `jpegli`, and per-tile `4:2:0` JPEG gate

Evaluated MozJPEG Tables 2/3/4 (MS-SSIM, ImageMagick/Robidoux, PSNR-HVS-M), raw
3-table `jpegli`, and a visually-lossless per-tile `4:2:0` chroma-subsampling
gate for `Hybrid` mode (`Q90 4:4:4` baseline).

Rejected all three in favor of 2-table `jpegli-YC135` (`4:4:4` default). Without
MozJPEG trellis quantization, Table 3 regressed `screenshot_web` `4:4:4` quality
(`-1.31 dB` PSNR, `+18.2%` EdgeMAE, `MaxE 52 -> 60` at `+0.8%` JPEG bytes), and
Tables 2/4 inflated iso-PSNR wire `+1.9%` to `+6.0%` on 4K/photo tiles. Raw
3-table `jpegli` lacked adaptive quantization, so its coarse `Cb` matrix
regressed worst-tile `SSIM_min` (`0.898 -> 0.865`) and `MaxE` (`52 -> 87` web,
`43 -> 82` 4K) on saturated blue/yellow UI. A visually-lossless per-tile `4:2:0`
gate had almost zero ceiling because low-chroma tiles already compress cheaply
via `4:4:4` DCT EOB: even an unreachable zero-FP oracle (`dDE_max <= 2.5`,
`dMaxE <= 6`) saved only `0.00%` of `desktop_4k` and `-0.24%` of
`screenshot_web` Hybrid wire (`-0.01%` to `-0.08%` for practical zero-FP gates)
while adding `0.71`–`1.46 ms/frame` of 1T scan overhead.

### RGB/BGR subpixel LCD edge-polarity `TextSafe` detection in Hybrid mode

Evaluated detecting horizontal RGB/BGR LCD subpixel antialiasing fringing
(`B - R` vs `G[x+1] - G[x-1]` polarity, wide-baseline chroma-centered `w2`, and
tint-invariant 2-channel monotone phase-shift `ph1` with optional 2D vertical
guards) strictly incrementally on top of `Palette <= 256`, `35%` dominant-color
Misra-Gries, and bimodal gradient `is_bimodal_text_safe`.

Rejected at Phase 0 on five independent disqualifiers. First, zero real-corpus
true positives remained after bimodal `TextSafe` (`ide_corpus` 4K subpixel-RGB
frames had `0/4,320` `Photo` quadrants; `screenshot_web` and `desktop_4k` had
zero subpixel-AA quadrants; bimodal `TextSafe` already caught `32/62` realistic
PangoCairo subpixel-AA tiles including `6/6` smooth gradients/frosted terminals
and `12/18` photo overlays). Second, raw `B - R` polarity failed both precision
and recall (`126/1,574` `photo_3d` FPs bloating `Q85 4:2:0` wire `+34.79%`, and
only `4/30` recall on remaining subpixel tiles). Third, LCD `+/-0.33 px` R/B
shifts are physically indistinguishable from camera lens lateral/radial
chromatic aberration: even tint-invariant `ph1` triggered `1`–`10/1,574` FPs on
unmodified `photo_3d` (`+2.08%` wire) and `22`–`29/189` (`11.6%`–`15.3%`) FPs on
`photo_pano` under `0.08%`–`0.25%` radial CA (`6`–`11/189` even with a 2D
vertical guard, since midline radial CA is purely horizontal). Fourth, broadband
photo/noisy tiles that bypass bimodal `TextSafe` bloat `3.98x`–`4.88x` at
`Q85 4:2:0` (`2.10x`–`2.70x` at `Q90 4:4:4`) when forced to lossless `AosZstd`;
adding a smooth-background gate dropped `100%` of photo overlays and noisy
gradients, leaving only tiny 1-word gradient buttons at `4.46x` Q85 wire. Fifth,
unlike bimodal `TextSafe` (early-bailing `1,574/1,574` photo quadrants at
`63.2%` of rows), subpixel polarity cannot bail out early and adds `+36.7%` to
`+57.9%` 1T photo scan time without ~800–1,200+ lines of multiply-heavy 4-arch
SIMD.

### Stateless unhinted 2D Stage 3 `CopyRect` detection

Evaluated running 2D patch matching (`stage3_2d` in
`crates/speshka/src/filtering/scroll.rs`)
unconditionally without pointer/scroll translation hints, including an
ultra-lean stateless variant (`28x20` patch, 1024-slot 4 KiB table,
`+/-192 x +/-140` search), against gating `stage3_2d` on pointer/scroll
translation hints (`36x36` / `28x24` in a 2048-slot 8 KiB L1d table) while
keeping Stage 1 vertical/multi-pane, Stage 2 1-row 256-slot horizontal/sidebar
(`stage2_horizontal`), and `try_last_copy_rects` frames `2..N` stateless.

Rejected stateless Stage 3 because full unhinted `S2+S3` added `+21.98` to
`+27.53 us` cold DRAM on non-scroll frames (`stage3_2d` alone `17.03`–
`21.69 us`). Even the ultra-lean stateless variant still regressed `Def` MT
(`tab_4k_aba_return +3.5%`, `popup_4k_close +8.4%`,
`hybrid_mixed_128_incremental +6.2%`, `aos_crop_40_xrgb +3.0%`,
`scroll_4k_full_dy1200 +4.7%`) and `A6` MT (`hybrid_mixed_128_incremental
+2.1%`, `aos_crop_120_xrgb +2.8%`), degraded 2D recall (missing
`c2d_diag_4k_m96_m64` `0/1` and hitting `9/10` on `c2d_diag_4k_smooth_10f`),
and bloated `scroll.rs` `.text` (`112.8 KiB`, Tier-0 stack `472 B` vs `328 B`).
Gating `stage3_2d` on translation hints eliminated unhinted miss cost
(`+0.0 us`) while keeping `100%` recall across all 14 2D workloads (including
unhinted frames `2..10` drag and diagonal inertia via `try_last_copy_rects`).

### Full-motion bypass skipping Phase-A hashing and `CacheHit` lookup

Evaluated skipping Phase-A tile hashing and `CacheHit` lookups once sustained
full-motion churn triggers after `K` consecutive frames (`Design B`, tested at
`K = 4`, `K = 8`, and with 1-in-16 tile probing), compared to bypassing only
S3-FIFO L2 admission while keeping hashing and `CacheHit` lookups active
(`Design A`, `K = 8`).

Rejected skipping hashing and `CacheHit` lookups because it broke
return-to-cached-content hits on same-surface return after 30–60 motion frames
(`0.0%` vs `100.0%` hit rate; `3.13 MB` Lossless, `2.04 MB` Hybrid `Q90 4:4:4`,
and `1.84 MB` Hybrid `Q85 4:2:0` return wire vs `3,282 B`), eliminated
static-overlay hits during partial-screen motion (`0/105` vs `15/105` hits,
`+499 KB` Lossless / `+243 KB` Hybrid wire), and at `K = 4` broke 8-tab cycling
(`0.0%` hit rate on passes 2–3 vs `98.2%` at `K = 8`; 1-in-16 probing recovered
only `13.4%`). On pure sustained 4K motion, skipping hashing added only `-0.1%`
to `-1.4%` 1T E2E over admission-only bypass (and regressed
`motion_4k_mixed83_lossless_60f` `+2.0%` MT), whereas admission-only bypass
(`K = 8`) already cuts client L2 `VmRSS` `-80.4%` to `-87.2%` and lossless
decode `-19.7%` to `-27.8%` MT while preserving `100%` hit rates.

### Write-side `write_vectored` tile batching and read-side `BufReader` bypass

Evaluated two zero-copy socket framing changes alongside read-side exact
bounded reads (`read_exact_vec`, kept to eliminate `> 64 KiB` realloc cliffs):
(1) write-side `write_vectored` (`IoSlice`) tile batching (`+408` net prod
lines across `crates/wprs-protocol/src/serialization/framing.rs` and
`crates/wprs-protocol/src/serialization/mod.rs` with
a 4 KiB inline fast path and persistent scratch) to avoid `BufWriter` copies on
`> 4 KiB` payloads, and (2) a read-side `BufReader` `>= 32 KiB` direct-read
bypass (`+75` prod lines).

Rejected both. For write-side `write_vectored`, despite wins on synthetic
uncompressible `dithered_photo_4k`, incremental alignment-controlled E2E MT
(`A6`, 9 pairs) on real workloads was flat or regressed (`e2e_aos_4k_xrgb
-0.24%` `5/9`, `e2e_aos_4k_argb +4.42%` `2/9`, `e2e_cold_4k_first -0.21%`
`3/9`, `e2e_screenshot_web_14f -0.60%` `4/9`, `e2e_hybrid_4k_q90_444 +0.54%`
`4/9`), final `Def` 1T E2E regressed `+2.45%` to `+4.91%` on 7/8 workloads
(`0/5`–`2/5` wins), and 50 Mbps WAN high-priority interleaving showed severe
tail jitter (`1.13 -> 46.30 ms` `Def`, `1/3` wins) vs stock `BufWriter`. For
read-side `BufReader` `>= 32 KiB` direct bypass, pinned same-CCX `A6`
`read_loop` CPU regressed `+11.7%` on `dithered_photo_4k` (`4.522 -> 5.053 ms`)
and `+14.5%` on `aos_4k_xrgb` (`1.927 -> 2.207 ms`) because `BufReader(256 KiB)`
already coalesces 2–4 tiles per `recvfrom()` syscall and L2-hot userspace
copies beat issuing extra per-tile syscalls.

### Bit-exact lossless temporal `DeltaTile` (`curr - prev` / `curr ^ prev`)

Evaluated bit-exact temporal pixel deltas (`curr.wrapping_sub(prev)` /
`curr ^ prev`) across 55 workloads (modal focus scrims, hover tints, text
selections, glass HUDs, and sparse overlays), 14 delta formats, and 8
zero-double-encode selectors, strictly guarded by a 1-bit per-quadrant
`prev_lossy` bitset in Hybrid mode so JPEG tiles are never delta bases.

Rejected at Phase 0 on six independent grounds. First, `prev_lossy` collapses
Hybrid mode, blocking `95%`–`100%` of dirty photo tiles and `57/148` tiles
(`~65%` of wire) on 4K web (dark 45% scrim Oracle `-2.5%` Q90 / `-2.7%` Q85 and
`0.0%` on selector `S4`; light 35% scrim `-4.7%` / `-5.2%` `S4`; all photo
hovers, tooltips, subtitles, and rubberbands `0.0%`), while on photo workloads
where Lossless deltas win (4K subtitles `218.7 -> 101.2 KB`), Hybrid Q90
baseline without deltas is already smaller (`92.4 KB`). Second, multiplicative
alpha scrims scale delta gradients by `a / (1 - a)` (`0.82` at 45% dark scrim
yielding `-4.0%` Lossless Oracle and `0.0%` `S4` on 4K web; `4.56` at 82% glass
HUD where `curr` beats `delta`), while tight dirty-bbox cropping already
eliminates `68%`–`96%` of sparse overlay wire (`-91.3%` rubberband, `-96.1%`
crosshair, `-83.3%` 1-line selection). Third, workloads fragment across
incompatible delta formats (SubGreen+predicted for photos/scrims, raw 3-byte
for subpixel-RGB IDE, palette-XOR for inverse video, palette-sub for UI hover).
Fourth, uncached frame-dependent deltas cannot populate frame-independent
S3-FIFO L2 `ClientTileCache`, turning a 2-cycle modal open/close from `2.58 MB`
into `~4.92 MB` (`+91%` worse on dark scrim, `+62%`–`+70%` on light scrim,
`+46%` on IDE selection). Fifth, preserving `prev` during synchronous Phase A
breaks `finish_full_quadrant` shadow-read elision (`+1.87 ms` at 16T = `+103%`
on Phase A, plus `+0.59 ms` AVX2 selector = `+51.4%` total encode slowdown on
`warm_4k_full_diff` with `0 B` saved), and 2-slot swapchain AVX2 decode is
`1.42x`–`2.15x` slower on 4K frames (`2.10 -> 2.97`–`3.55 ms` dark scrim,
`2.23 -> 3.58`–`4.54 ms` light scrim, `1.77 -> 3.04`–`3.80 ms` warm diff at 8T).
Sixth, safe implementation across Phase A, `prev_lossy`/`CopyRect`,
`ServerTileCache`, wire framing, 2-slot swapchain, and five SIMD tiers costs
~`1,150`–`1,750` net prod lines for negative end-to-end value.

### Custom RLE and long-match sequence emission on mixed `AosZstd` tiles

Evaluated emitting custom zero-run (`offset = 1`, `ml >= 8..32`), any-byte /
3-byte pixel (`offset = 1, 3`), 2D vertical (`offset = row_bytes`), and
lightweight L1-hash long-match (`ml >= 12..24`, `step = 3, 4`) sequences via
`ZSTD_compressSequencesAndLiterals` on non-literal-only `AosZstd` BGR tiles to
avoid short matchfinder overhead on mixed UI+photo regions while keeping zero
wire or decoder changes.

Rejected because unconditional RLE bloats real UI and text workloads (`+4.98%`
Lossless / `+8.44%` Hybrid web, `+6.98%`–`+9.67%` warm 4K desktop, `+82.24%`
4K IDE for `ml >= 12` zero-runs; pure `offset = 3` pixel RLE also regresses
stock Zstd decode `+92%` to `+308%` by missing libzstd's fast `offset = 1`
RLE copy loop), 2D vertical scanning slows encode `+57%` to `+131%` with
negligible wire gain, and custom L1 long-match hashing still bloats Hybrid web
(`+1.52%`) and IDE (`+1.95%`) while running `+2.9%` to `+13.5%` slower than
libzstd's fused `L-2` + Huffman + `MinMatch(7)` matchfinder. Even with a fast
AVX2/SWAR zero-run emitter (`-37%` to `-51%` isolated Zstd encode, `-24%` to
`-30%` decode), safe zero-double-encode non-zero-match strip selectors yield
only `-0.17%` to `-0.41%` total wire on real web/desktop while regressing 1T
encode on 4K desktop (`+2.0%`), IDE (`+2.1%`), and cropped AoS (`+1.1%` to
`+5.9%`) due to per-tile probe cost; looser selectors immediately bloat warm
4K (`+0.26%` to `+0.96%`) and IDE (`+0.87%` to `+1.97%`). On pure photo and
cropped AoS tiles where RLE helped, tuning the existing
`probe_literal_only_huffman` thresholds captured `2x` larger CPU gains (`-8%`
to `-15%` 1T encode) with zero added code complexity.

### Streaming tile empty-flush threshold and `write_loop` `BufWriter` cap

Evaluated adding a non-zero buffered-byte flush threshold (`8`–`128 KiB` or
never) on `TryRecvError::Empty` and lowering `MAX_COALESCED_TILE_BYTES`
(`32`–`128 KiB`) in `StreamingCompressedTiles::framed_write_with_interleave`,
plus capping `write_loop`'s `BufWriter` capacity from `wmem_max` (`4`–`16 MiB`)
to `wmem_max.min(256 KiB)` or `wmem_max.min(512 KiB)` across 12 real streaming
workloads over `UnixStream::pair()` (localhost, 50 Mbps, and 10 Mbps paced
relay; both 16C/8D MT and 1T).

Rejected at Phase 0. First, `framed_write_with_interleave` already flushes on
every `TryRecvError::Empty` (`0 B` threshold) before blocking for the next tile
(disabling mid-frame flushes regressed full-frame localhost MT E2E `+28.6%` to
`+40.4%` and 1T E2E `+39.4%` to `+93.8%`, plus `+33.9%` 1T on 4K scroll).
Raising the empty-flush threshold above `0 B` monotonically degraded
time-to-first-tile and 1T E2E (`+3.2%` to `+30.6%` on 4K cursor/highlight,
`+2.1%` to `+13.9%` on `hybrid_cold_4k_first`, `+3.3%` to `+18.1%` on
`screenshot_web`) because saving a `~1 us` `write()` syscall is dwarfed by
delaying `wprsc` decode `100`–`600 us` for the next tile; WAN E2E was
wire-bound (`+/-0.3%`) with `0 B` achieving the lowest TTFT. Lowering
`MAX_COALESCED_TILE_BYTES` below `256 KiB` multiplied `write()` syscalls
(`photo_3d` `15 -> 52`, E2E `+11.9%`) with no TTFT gain. Second, capping
`write_loop`'s `BufWriter` to `256 KiB` clashed with
`MAX_COALESCED_TILE_BYTES = 256 KiB` (batch overshoot + framing headers caused
mid-tile auto-flushes followed immediately by `stream.flush()`, raising
`photo_3d` `write()` syscalls `+60%` from `15.5 -> 24.8`), while capping at
`512 KiB` was flat on MT/1T/WAN E2E and saved `0 KiB` of real `VmRSS`
(`AnonHugePages = 0 KiB`, shrinking only unused `VmSize` because Linux
demand-pages `BufWriter` and flushes occur at `<= 256 KiB` payloads).

### Conditional `SubGreen` (`NoSubGreen` flag) on `AosZstd` tiles

Evaluated adding a per-tile `NoSubGreen` mode (encoding raw 3-byte BGR instead
of `(B - G, G, R - G)` inside an unused 1-byte payload tag bit at `+0 B/tile`)
to avoid decorrelating RGB subpixel-AA fringes on UI and IDE `AosZstd` tiles.

Rejected because under adaptive 4-predictor `{None, Sub, Up, SubUp}` filtering
(`L-2` + Huffman + `MinMatch(7)` and literal-only 4-way Huffman), unconditional
raw BGR bloats every workload: `+5.31%` across 6 real 4K IDE/terminal/web-docs
captures (`+2.17%` to `+6.55%` on the 4 RGB subpixel-AA captures; `+7.56%` to
`+12.33%` on grayscale-AA), `+22.35%` Lossless / `+17.63%`–`+18.95%` Hybrid web
screenshots, `+26.31%` cold 4K desktop, `+15.87%` / `+13.12%` warm 4K desktop,
`+8.65%` photo/3D, and `+5.94%`–`+7.32%` synthetic full/cropped AoS (`L1` +
`MinMatch(7)` behaves identically). Even an unreachable zero-cost per-tile
oracle (`min(SubGreen, NoSubGreen)`) saves only `-0.14%` on 4K IDE (`-0.03%` to
`-0.50%` on individual subpixel-AA captures), `-0.18%` Lossless / `-0.11%`
Hybrid web, `-0.03%`–`-0.05%` cold 4K desktop, and `0.00%` (`0/70`–`0/76` tiles)
on warm 4K desktop; the only `> 1%` oracle (`-1.83%` photo/3D, `-2.02%`–`-2.45%`
photo-tiled stress frames) comes exclusively from 4 synthetic/dithered CG
renders (`0/210` wins on real camera photos). Across 25 cheap sampled-row
(`2`/`4`/`8`-row `Up`, `Sub`, `Best4`, `NZ`, `H0`, and fringe) selectors, every
zero-double-encode rule bloats real web (`+0.04%`–`+1.70%`, worst image
`+1.03%`–`+7.69%`) and IDE (`+0.02%`–`+1.05%`) while regressing AVX2 1T encode
CPU (`+0.75%`–`+1.54%`) and failing to justify a new wire tag plus `NoSubGreen`
encode/decode/fused-`Up` kernels across all 5 SIMD backends. On UI/IDE tiles,
the dominant gap vs `SubGreen` adaptive filtering is instead the `None`
predictor (`p_mode = 0`, also rejected below due to `libzstd` `offset = 3`
decode stalls), which alone saves `-10.22%` (`-10.38%` oracle) on 4K IDE and
`-3.60%`–`-5.10%` oracle on warm 4K desktop; even on top of
`min(Base, SubGreen+None)`, adding `NoSubGreen` yields only `-0.04%`–`-0.06%`
on web and `0.00%` on warm 4K desktop.

### `None` predictor (`p_mode = 0`) on text and UI `AosZstd` tiles

Evaluated selecting whole-tile, strip-level, or per-row `None` prediction
(`p_mode = 0`) with existing `SubGreen(BGR)` on `AosZstd` text/UI tiles (zero
wire or decoder changes) so cross-line LZ77 glyph matches survive instead of
being broken by per-row SAD picking `Up` on blank rows.

Rejected due to a severe Zstd decompression regression caused by `offset = 3`
overlapping copies on 3-byte-packed BGR streams. A zero-double-encode 8-row-pair
selector (`nfS8 <= 22%`, `nfSh24 >= 55%`, `vs8 <= 15%`, `2*nfV >= nfH`,
`area >= 2048`) cleanly captured wire savings (`-9.75%` IDE 4K, `-7.59%` cropped
IDE, `-3.05%` to `-4.36%` warm 4K diffs, `-1.40%` to `-2.18%` web screenshots,
`+0.00%` across `2,099` photo/cropped-AoS tiles, `+0.17%` worst real image,
`+0.00%` worst adversarial tile), while per-row rules bloated IDE (`+1.30%` to
`+3.28%`) and strip rules slowed encode (`+5.1%` to `+9.1%`). However, real
`release-lto` AVX2 benchmarks showed decode regressing `+45.1%` 1D (`4.87 ->
7.07 ms/frame`, `0/11` wins) and `+33.3%` 8D MT (`0.78 -> 1.04 ms/frame`, `0/9`
wins; `+48.1%` 1D / `+41.2%` 8D MT on subpixel-RGB IDE), `+4.6%` to `+5.6%` 1D
on web screenshots, and `+9.8%` to `+10.5%` 1T on warm 4K, while the selector
scan slowed non-IDE encode `+0.3%` to `+1.2%` 1T (`236 Mbps` 1T CPU breakeven
on IDE). Root cause: under `p_mode = 0`, `SubGreen(BGR)` turns every non-black
background (including `#ffffff` and `#1e1e1e`) into period-3 repeats (`86%`–
`91%` of tile bytes), which Zstd encodes at `offset = 3` (`23.8%` of IDE match
bytes vs `1.6%` baseline). In `libzstd`'s `ZSTD_overlapCopy8`, `offset = 3`
produces `diff = op - ip = 9 < 16`, so `ZSTD_wildcopy`'s `COPY8` loop reads 1
byte behind the previous 8-byte store on every iteration and stalls x86-64
store-to-load forwarding (`+83.9%` Zstd decode, `48.9 -> 89.9 us/tile`, swamping
the `-18.8%` unfilter saving). Whole-tile `Sub` (`p_mode = 1`) verified the root
cause by dropping `offset = 3` to `0.0%` and cutting Zstd decode `2.21x`
(`40.6 us/tile`), but bloated wire `+4.30%` on IDE (`+6.64%` hybrid web). No
zero-wire-change mitigation helped: Zstd `L1`, `L-3` to `L-10`, `MinMatch` 4–6,
and mixing `Up` on identical rows all remained `+45%` to `+98%` slower in Zstd
decode, and even subtracting the dominant background pixel still left `18.2%`
`offset = 3` match bytes (`+50.6%` Zstd decode). A ~20-line portable C
`ZSTD_wildcopy` constant-pattern patch eliminates the STLF stall, flipping
triggered IDE Zstd decode `-54.1%` (`89.5 -> 41.1 us/tile`) and E2E IDE decode
`-14.2%` to `-15.2%` vs stock baseline, so `p_mode = 0` remains blocked on raw `AosZstd` unless
clients ship a patched `libzstd` short-offset wildcopy (`BandRepRow` later
captured larger text/UI wire savings on stock `libzstd 1.6.0` without this
cliff).

### Per-channel planar literal-only Zstd (`[G, B-G, R-G]`) on `AosZstd` tiles

Evaluated separating filtered `SubGreen(BGR)` residuals into per-channel planar
blocks (`[G, B-G, R-G]` 3-block or `[G, (B-G)||(R-G)]` 2-block) via
`ZSTD_compressSequencesAndLiterals` (`Nb_Sequences = 0`) using an unused 1-byte
payload tag bit (`+0 B/tile`), along with alternate color transforms (`R-B`,
bijective 8-bit modular `YCoCg`), per-channel `{None, Sub, Up, SubUp}`/`Paeth`
predictors, and per-channel `H0` probe expansion.

Rejected on real-workload wire ceiling, CPU regressions, and five-architecture
decoder complexity. On currently triggered literal-only tiles, 3-block
`[G, B-G, R-G]` cut wire `-2.47%` (`-2.87%` of `Huf4x`, `-82.9 KB/frame`) on
lossless photo/3D, `-2.23%` on synthetic 4K photo AoS, and `-1.00%` to `-1.37%`
on cropped AoS, but saved only `-0.07%` on lossless web (`4/1,086` tiles) and
cold 4K desktop (`1/100`), `-0.01%` on Hybrid web (`3/1,137`), and `0.00%` on
Hybrid 4K desktop, warm 4K diffs, and 4K IDE. Even an unreachable zero-cost
per-tile oracle across all `AosZstd` tiles saved only `-0.32%` on lossless web
(`-5.5 KB/frame`), `-0.26%` cold 4K, `-0.10%` warm 4K, `-0.04%` Hybrid web, and
`0.00%` on Hybrid 4K desktop and 4K IDE (Hybrid routes photos to TurboJPEG, and
UI/text tiles rely on 3-byte LZ77 matches); zero-double-encode per-channel `H0`
probes captured `-0.08%` to `-0.16%` on lossless web and `-0.00%` to `-0.01%`
on Hybrid web. Two-block `[G, (B-G)||(R-G)]` lost `40%`–`65%` of the wire gain
(`-1.46%` photo/3D, `-0.80%` 4K photo, bloating tinted CG tiles) and errored on
incompressible `256x256` tiles (`131,072 B == ZSTD_BLOCKSIZE_MAX`); `R-B` and
modular `YCoCg` bloated photo/3D (`+0.69%` to `+1.58%`) and cropped AoS. In
`release-lto` AVX2 benchmarks, 3-block planar regressed encode `+4.9%` to
`+6.1%` 1T on full `256x256` photo tiles (`+11.4`–`11.7 us/tile` deinterleave
plus `+6.5%`–`+7.3%` Zstd encode for 3 Huffman tables vs 2; direct planar
filtering remained `+7.5`–`8.3 us/tile` slower than AoS) for `-1.2%` to `-1.7%`
1T decode (`737`–`829 Mbps` 1T breakeven). On `<= 128 KiB` cropped/partial
tiles, splitting 1 block into 3 inflated Zstd encode `+36.8%`–`+43.1%`, Zstd
decode `+36.2%`–`+40.3%`, and planar unfilter `+27.0%`–`+71.9%`, regressing
total 1T encode `+7.3%`–`+9.8%` and decode `+10.8%`–`+14.2%` (`34`–`69 Mbps`
breakeven; `+4.5%`–`+11.2%` on triggered web/4K tiles). Gating to `> 128 KiB`
tiles dropped cropped AoS, cold 4K, and all Hybrid workloads to `0.00%`, leaving
only `-2.09%`–`-2.17%` on pure lossless photos with `+4.9%`–`+6.1%` slower
encode, unjustifiable for a wire-format bump, `+3.0 MiB` worker scratch RSS at
16C, and ~800–1,200+ lines of planar deinterleave and five-backend SIMD decode.

### LPT tile scheduling across encode, streaming decode, and batch decode

Evaluated longest-processing-time-first (LPT) tile dispatch across all three
parallel tile pipelines: encode Phase B (free Phase-A metadata tiers `E1a`
per-bucket / `E1a_solid_main` / `E1b` global, plus 1-byte previous-frame
`ShadowBuffer` cost hints `E2a`/`E2b`), streaming decode (`D2` zero-stall
5-bucket / `BinaryHeap` priority queues over `crossbeam_channel`, pure FIFO
`Mutex`+`Condvar` control, and 4-tile/8-tile/`100 us` initial reorder windows),
and batch `decompress_and_unfilter` (`D1` 5-bucket and full score sort).

Rejected across all three surfaces. On encode Phase B (`16C/8D` and `8C/4D`),
per-tile durations do span `~2 us` (`Hit`/`Solid`) to `~490 us` (`Jpeg`), yet
global LPT (`E1b`, `E2b`, and even an exact-duration live oracle) destroys
Phase A->B L2/CCX work-stealing affinity and regresses `16C` encode `+2.16%` to
`+4.26%` geomean (`+5.9%` to `+14.3%` on 2-pass 4K, `+7.1%` to `+12.6%` on 4K
IDE) and `8C` encode `+2.73%` to `+2.86%` (`+5.5%` to `+9.3%` on warm 4K diffs);
on live streaming localhost, global encode LPT also causes Johnson's-rule TTFT
starvation (`+7.7%` to `+13.0%` E2E regression when all 16 workers start on
`500`–`800 us` tiles). Affinity-preserving per-bucket LPT (`E1a`) has only
`-0.2%` to `-1.4%` simulated ceiling and regresses alignment-controlled encode
(`+2.42%` `16C/8D`, `+0.14%` `8C/4D` A6) and `8C/4D` E2E (`+0.68%` A6 / `+1.70%`
Def); emitting `Solid` serially on the main thread (`E1a_solid_main`) delays
pool launch (`+1.12%` A6 `8C/4D` E2E), and 1-byte previous-frame hints (`E2a`)
add `ShadowBuffer` state and `AtomicU8` writeback overhead (`+2.70%` Def /
`-0.37%` A6 `16C` enc, `+0.93%` A6 `8C/4D` E2E) without beating stock even on
correlated animations. On streaming decode (`wprsc`), `wprsd` completion order
is anti-LPT (`46%`–`58%` of heaviest 10% tiles arrive in the final 25%), but at
`50 Mbps` WAN the pipeline is wire-bound (`0.19`–`0.46 ms` post-last-tile
tail = `0.1%`, `0.00%`–`+0.01%` delta even for a full oracle; initial reorder
windows add `+0.1`–`0.24 ms` stalls). On localhost, replacing lock-free
`crossbeam_channel` `recv()` with a `Mutex`+`Condvar` single-reader queue adds
`+3.48%`–`+5.19%` (`16C/8D`) and `+1.50%`–`+5.68%` (`8C/4D`) sync overhead
(measured directly via the `d2_fifo` control), causing `d2_bucket` to regress
standalone streaming decode on small/fast frames (`+42%`–`+64%` cursor updates,
`+8.5%`–`+15.7%` popup close, `+3.3%`–`+14.1%` 4K IDE) and `8C/4D` streaming
E2E (`+0.74%` A6 / `+2.41%` Def), leaving only `-1.38%` A6 (`-1.77%` Def) on
`16C/8D` localhost E2E for `~115` LOC of tricky blocking concurrency code.
Batch `decompress_and_unfilter` (`D1`) is benchmark/test-only (never called by
`wprsc`) and nets only `-1.23%` (`8D`), `-1.01%` (`4D`), and `-0.98%` (`16D`)
A6 geomean while regressing `ide_corpus` (`+5.0%` `8D`) and lossless web/4K
(`+2.2%`–`+4.8%` `16D`) by disrupting raster output-buffer write locality.

### Non-period-3 `p_mode = 0` (`None`) `AosZstd` text/UI tile layouts

Evaluated four non-period-3 `p_mode = 0` (`None`) tile layouts designed to
capture cross-line LZ77 text/UI savings without `libzstd`'s period-3 `offset =
3` (`diff = 9 < 16`) store-to-load forwarding decode cliff (`+82.9%` Zstd
decode / `+45.2%` 8D AoS MT on 4K IDE): 4-byte raw `BGRX_Raw` (`offset = 4`,
zero SIMD), 4-byte `SubGreen` `BGR0_SG` (`offset = 4`, 2-insn enc / 3-insn
dec), per-row planar `RowPlanar_SG` (`[G | B-G | R-G]` per row, `offset = 1`,
`192 KiB`), and tile-planar `TilePlanar_SG` (3 contiguous `64 KiB` planes in
1-stream, 3-block flushed, and 3-stream variants, `offset = 1`), alongside
raw-channel planar variants, inline 4-byte alpha on translucent `Argb8888`, and
a 12-point Zstd encoder sweep (`L-3`/`L-2`/`L-1`/`L1` x `MinMatch` `4`–`7`;
`libzstd 1.5.7` rejects `MinMatch(8)`).

Rejected all four. Both planar layouts (`RowPlanar_SG`, `TilePlanar_SG`) broke
multi-channel LZ77 glyph matches, exploding sequence counts `2.53x`–`2.83x`
(`974 -> 2,469`–`2,754 seq/tile`), bloating 4K IDE wire `+20.8%` to `+46.9%`
across every Zstd level and `MinMatch` (even `+21.1%` to `+22.1%` on grayscale-
AA syntax-highlighted IDE with 3-block flushing, `0` RLE blocks), bloating web
(`+0.42%` to `+3.39%`) and warm 4K (`+2.47%` to `+8.59%`), and slowing 4K IDE
encode `+44.5%` to `+54.2%` 1T (`+33.7%` to `+39.5%` 16C MT) and decode `+14.3%`
to `+17.1%` 1T (`+14.8%` to `+18.0%` 8D MT). Both 4-byte layouts eliminated
`offset = 3` (`24.0% -> 0.0%`, shifting to `20.2%`–`27.0%` `offset = 4`) and
killed the IDE Zstd decode cliff (`88.2 -> 48.8`–`49.7 us/tile`), but expanding
tiles `+33.3%` (`192 -> 256 KiB`) plus requiring `L-1` (`stepSize = 2`) instead
of `L-2` (`stepSize = 3`) produced an unfavorable tradeoff. Without `SubGreen`,
`BGRX_Raw` halved IDE savings (`-5.61%` gated / `-5.75%` uncond vs `-9.91%` for
3-byte `None`) while bloating every non-IDE workload (`+2.31%` Lossless /
`+3.73%` Hybrid web, up to `+19.82%` on `news.ycombinator.com`, `+1.00%` to
`+2.64%` 4K desktop, `+2.55%` cropped editor; `37.6%` precision) and slowing
IDE encode `+14.7%` 1T / `+10.2%` 16C MT. `BGR0_SG` (`L-1_MM7`) kept only
`-4.42%` gated 4K IDE wire (`-2.86%` RGB subpixel-AA, `-0.44%` Lossless /
`-0.66%` Hybrid web, `-2.02%` / `-2.88%` warm 4K) while bloating 4K desktop
(`+0.20%` to `+0.47%`) and `6/14` web pages (up to `+1.10%`; `68.7%` overall
precision, `71.1%` tightened), slowing encode `+16.5%` 1T / `+8.6%` 16C MT on
IDE (`+19.2%` 1T / `+5.4%` 16C MT on subpixel-AA IDE, `+11.2%` 1T / `+8.6%` 16C
MT on Hybrid web, `+10.7%` to `+16.1%` 1T on warm 4K), still slowing non-IDE
Zstd decode `+13.9%` to `+15.0%` from `+75%`–`+79%` extra sequences (`1T` net
CPU breakevens `50`–`51 Mbps` web, `117 Mbps` subpixel IDE, `214 Mbps` all IDE,
`202`–`220 Mbps` warm 4K), and adding a wire-incompatible tag, 5-arch SIMD plus
selector, and `+1.5 MiB` worker scratch RSS. Inline 4-byte alpha saved `-5.3%`
to `-24.1%` (`-14.5%` to `-24.1%` when separate alpha exceeded `70 KB/frame`)
only on translucent non-constant-alpha `Argb8888` IDE frames, which are rare
relative to opaque `Xrgb8888` surfaces.

### Unconditional optimal JPEG Huffman coding (`optimize_coding = TRUE`)

Evaluated enabling libjpeg-turbo two-pass optimal Huffman coding
(`cinfo.optimize_coding = TRUE`) unconditionally (and tile-size-gated) on
perceptual `jpegli-YC135` `Hybrid` JPEG tiles (`Q90 4:4:4`, `Q85 4:2:0`,
`Q85 4:4:4`, `Q95 4:4:4`, `Q75 4:2:0`), plus omitting the 18-byte JFIF `APP0`
marker (`write_JFIF_header = FALSE`).

Rejected as an unconditional (or tile-size-gated) default; WAN-gated
`optimize_coding` (activated dynamically by `LinkEstimator` below `150 Mbps` on
`>= 8` workers or `40 Mbps` on `< 8` workers) and omitting `JFIF APP0` (bundled
with abbreviated `DQT`/`DHT` streams) were subsequently landed. Optimal Huffman
is 100% bit-exact (`0` pixel
diffs across `15,020` tiles, `0` tiles regressed in size), shrinks wire across
every workload (`-6.9%` to `-9.6%` total / `-8.4%` to `-12.5%` JPEG on photos,
`-6.1%` to `-6.8%` on `128x128` splits, `-2.1%` to `-2.5%` on cold 4K, `-18.6%`
to `-38.7%` on small cropped tiles via `-262` to `-308 B/tile` shorter `DHT`
plus shorter `SOS` scans), speeds up `tj3Decompress8` decode (`-1%` to `-7%`),
and triggers zero steady-state `mmap`/`munmap` churn. However, two-pass coding
slows isolated JPEG tile encode `2.0x`–`2.45x` (`+74%` to `+145%`), regressing
16C/8D MT encode `+8.2%` to `+84.0%` (`Q90 4:4:4`) / `+5.2%` to `+52.0%`
(`Q85 4:2:0`), 1T encode `+8.6%` to `+88.5%`, localhost `UnixStream` E2E
`+7.3%` to `+25.0%` (`Q90 4:4:4`, `0/9` wins) / `+3.3%` to `+19.8%`
(`Q85 4:2:0`), and 16-worker `VmRSS` `+2.2` to `+7.3 MiB` (retained in thread
arenas across `malloc_trim(0)`). Full-frame breakeven is `28`–`86 Mbps` 1T
(`246`–`673 Mbps` 16C MT), while live WAN E2E wins unanimously at `50 Mbps`
(`-0.7%` to `-7.6%`, `-1.5` to `-10.6 ms/frame`) and `10 Mbps` (`-0.8%` to
`-7.3%`, `-8.1` to `-53.0 ms/frame`), so unconditional or tile-size-only
enabling remains rejected. Omitting `JFIF APP0` alone saved only `-18 B/tile`
(`-0.05%` to `-0.12%` of real frame wire) and only earned its keep once bundled
with abbreviated `DQT`+`DHT` omission (`-587 B/tile` total).

### Symmetric CCX / L3-slice worker thread affinity (`sched_setaffinity`)

Evaluated pinning `WorkerPool` threads on Linux via `/sys/devices/system/cpu`
L3 `shared_cpu_list` and NUMA topology (`A1_L3_Blk` contiguous L3 blocks
preserving Phase A->B neighbor stealing, `A1c_L3_Clr` plus caller pinning,
`A1r_L3_RR` round-robin L3 blocks, `A2_L3_Node` single-NUMA L3 blocks, and
`A3_Core` 1-core pinning) against Linux CFS default (`A0_OS`) on top of
auto-sized `1..=16` worker pools (`release-lto`, `-align-all-functions=6`, 3
interleaved passes across 1-CCX 8c, 2-CCX 16c, 4-CCX 32c, 2-NUMA 64c,
unpinned/clustered background hogs, and 2-process localhost `wprsd+wprsc` E2E).

Rejected all affinity policies. On uncontended 4-CCX 32c (16 workers across 4
L3 slices), CFS already spreads runnable wakeups dynamically while every
workers-only pinning policy regressed or stayed flat (`A1_L3_Blk` `+5.26%` enc
/ `+1.57%` dec, `A1r_L3_RR` `+0.88%` / `+0.35%`, `A2_L3_Node` `-0.35%` /
`+0.82%` / `+10.69%` swap, `A3_Core` `+2.98%` / `+0.39%`). On 2-NUMA 64c,
cross-NUMA L3 spreading regressed heavily (`A1_L3_Blk` `+4.37%` enc / `+11.67%`
dec / `+13.64%` swap; `A3_Core` `+6.41%` / `+14.14%`), while single-NUMA
`A2_L3_Node` recovered `-6.04%` enc / `-1.12%` dec on 64c at the cost of
`+4.13%` 4-CCX localhost E2E and `+10.69%` swap regressions. Pinning the caller
thread (`A1c_L3_Clr`) regressed decode `+54.4%` to `+64.4%` by restricting
subsequent thread inheritance to one CCX. On 2-process localhost `wprsd+wprsc`
4-CCX E2E, every workers-only policy regressed (`+1.13%` to `+5.88%` ALL,
`+20.80%` Hybrid for `A3_Core` due to cross-process core collisions). Worst of
all, under clustered background CPU load (`32c` with 16 busy threads pinned to
CCX 0-1), CFS cleanly migrated `wprs` onto idle CCX 2-3 while every pinning
policy trapped half the pool on the saturated CCXs, regressing encode
`+20.0%` to `+27.4%` (`+31.8%` to `+40.0%` Hybrid), decode `+20.4%` to
`+23.1%` (`+34.2%` to `+38.4%` Hybrid), and localhost E2E `+15.4%` to `+23.9%`.

### Fused `Sub3` / `SubUp3` inverse + `SubGreen`->`BGRA` decode

Evaluated extending the fused `Up` (`p_mode == 2`) single-pass decode kernel to
`Sub3` (`p_mode == 1`) and `SubUp3` (`p_mode == 3`) with `cur_dec` store elision
when `!next_needs_prev`, using a unified zero-spill AVX2 prototype
(`row_sub_or_subup3_subgreen_bgr3_to_bgra::<HAS_PREV, STREAM, CONST_ALPHA,
WRITE_DEC>`) verified bit-exact across 90 `filtering::` tests and 18 workloads.

Rejected at Phase 0 on four independent grounds. First, unlike `Up` (one
`vpaddb` with zero horizontal shuffle work), `Sub3`/`SubUp3` + `SubGreen`
executes `18` shuffle/shift uops per `48 B` on 2 shuffle ports (`9` cycles
minimum) plus a serial `carry` recurrence; fusing eliminates zero shuffle uops,
zero ALU uops, and zero framebuffer stores, only `4` L1d-hot `cur_dec` loads per
`48 B` (hidden behind the shuffle ports) and rare `cur_dec` stores (`WRITE_DEC
== false` occurs on only `1.0%`–`9.0%` of photo/web/4K `SubUp3` rows, `24.1%` on
IDE's `7.9%` `SubUp3` rows, and `24.9%`–`44.9%` of `Sub3` rows on real corpora,
i.e. `~1%`–`6%` of AoS rows). Even in an isolated row microbenchmark at
`tw = 256, STREAM = true` (`98.2%`–`100%` of real `p1+p3` rows), fusion saved
only `-2.1%` on `SubUp3` (`71.40 -> 69.89 ns/row`; `-1.0%` with per-pixel alpha)
and `-4.6%` on `Sub3 WRITE_DEC=false` (`65.05 -> 62.07 ns/row`). Second, total
`unfilter_aos_zstd_rows` is only `5.4%`–`18.4%` of 1T decode (`5.4%` Hybrid 4K,
`8.1%` Hybrid web, `11.1%` `photo_3d`, `11.9%` `aos_4k_256_xrgb`, `13.3%` LL
web), capping real-world decode impact at noise: interleaved `11p+1w`
`release-lto` A/B (`Def` and `-align-all-functions=6` `A6`, `100%` pixel parity)
measured `A6 1T` `Real10 +0.17%` (`photo_3d +0.25%`, `aos_4k_256_xrgb +0.67%`,
`syn_smooth_grad_4k +0.59%`, `syn_sub3_4k -0.62%`), `Def 1T` `Real10 -0.11%`
(`All18 -0.64%`), `Def 16D` `All18 -0.32%` (`AoS256 +0.23%`, `screenshot_web
+2.38%`), and `A6 16D` `All18 -0.25%` (`AoS256 +0.70%`, `ide_corpus +2.95%`).
Third, fusing non-streaming (`STREAM = false`) cropped AoS regressed MT decode
across all four MT matrices (`aos_crop_72_xrgb` `+2.95%` to `+14.40%`,
`aos_crop_120_xrgb` `+2.40%` to `+10.51%`, `0/11`–`4/11` wins) because
multi-threaded RFO framebuffer-store contention stalls the ROB inside the
serial `carry` prefix-sum loop. Fourth, the four AVX2 `unfilter_aos_zstd_rows`
instantiations bloated `+77.5%` (`19,084 -> 33,874 B`, `+14.8 KiB`;
`::<true, true>` `+93.8%`, `3,838 -> 7,438 B`), which would also require
maintaining five `unsafe` SIMD backends (`scalar`, `ssse3`, `avx2`, `avx512`,
`neon`) for near-zero real-world gain.

### Fused 3-operand `diff_and_update_row_from` and `!move_up` copy+hash

Evaluated fusing `ptr::copy_nonoverlapping(shadow[src_y], shadow[y], ov_bytes)`
and `diff_and_update_row(wl_shm[y], shadow[y])` inside
`diff_and_update_scroll_band_with` into a single 3-operand SIMD pass
`diff_and_update_row_from(wl_shm[y], shadow[src_y], shadow[y])` across all five
backends (`avx512`, `avx2`, `ssse3`, `neon`, `scalar`), along with non-temporal
streaming stores (`vmovntdq`) and `!move_up` (`dy > 0`) fused `copy_and_hash`.

Rejected at Phase 0 because the win vanishes on multithreaded hosts (`8C`,
`16C`, `2-NUMA`) and fails the resulting-complexity bar (`+816` net lines across
three files / five SIMD backends, plus four scroll-band helpers). Each column
stripe is only `512 B` (`SUBTILE_W = 128 px` = 8 cache lines, `1.6%` of a
32 KiB L1D), so baseline `memcpy` lands `shadow[y]` in L1D and
`diff_and_update_row` immediately reads it from L1D/STLF with zero writes on
clean scrolled rows; fusing saves zero DRAM or L3 bytes (`~100 MB/frame` on 4K
scroll saturates single-NUMA memory bandwidth at `~1.5`–`2.0 ms/f`). A
standalone 10-frame DRAM-cold C microbenchmark confirmed `16T` is flat
(`1.323` vs `1.312 ms/f`, `-0.8%` on 4K `dy=8`; `1.291` vs `1.345 ms/f`, `+4.2%`
on 4K `dy=128`; `0.312` vs `0.301 ms/f`, `-3.5%` on 1080p `dy=8`) despite
`-17.5%` on `1T`. Full alignment-controlled `release-lto` `wprs` sweeps (`Def`
and `A6`, 100% `dh=` parity) reproduced the exact split: `1T` won `-8.0%` to
`-27.5%` (`5/5` across all 13 scroll workloads), but `16C` (`9p+1w`) was flat
to mixed (`Def`: `-4.5%` to `+7.0%`, geomean `+0.7%`; `A6`: `-4.2%` to `+5.2%`
on 4K scrolls, `+18.0%` `1/9` on `smooth_1080p_10f`), `8C` was flat/negative
(`Def`: `-5.2%` to `+7.2%`; `A6`: `+19.5%` `0/5` on `smooth_1080p_10f`), and
`2-NUMA` regressed on smooth scrolls (`+8.2%` to `+18.7%`). Real web pages trim
constant margins at 16-px granularity (`dst_x = 16/48`), forcing column 0 onto a
partial-stripe split (`diff_and_update_row` + `diff_and_update_row_from`) that
becomes the `16C` straggler on 15-column 1080p. Non-temporal `vmovntdq` stores
also regressed (`+26%` to `+105%` on L3-resident 1080p; `+8%` to `+21%` on 4K
`dy=8..128` where `shadow[y]` was already read as `shadow[src_y]` inside the
same column pass). Pure `!move_up` revealed-band fused `copy_and_hash` alone
only skips L2-hot reads (`< 0.1%` on `16C`, `-1.7%` FullEnc on `1T` `dy=+1200`),
and extending `tile_hash.rs` with `Range<usize>` prefix copying (`+853` diff
lines) only affects at most one boundary band (`~2 us` on `16C`).

### Eliminating Hybrid `256x256` `shadow` re-reads via quadrant-first scanning

Evaluated eliminating the `0..ovf_ry` re-scan when `try_encode_2d` overflows 256
colors on splittable `256x256` Hybrid tiles, along with other remaining Hybrid
`shadow` re-reads (`is_bimodal_text_safe`, `top_deferred`, `MG verify2`,
translucent JPEG alpha extraction, and solid quadrants inside `256x256` tiles).
Phase-0 1T instrumentation (`release-lto`, `x86-64-v3`, `tcache=0`) across 17
Hybrid workloads showed `try_encode_2d` overflow accounts for only `0.4%`–`0.7%`
on 4K photos (`0.28`–`0.38 ms/f`, mean `ovf_ry = 1.0`–`1.2`), `2.6%`–`4.6%` on
web/desktop/IDE/motion (`0.62`–`2.35 ms/f`, mean `ovf_ry = 10.6`–`72.3`,
overlapped `shadow` reads `0.03x`–`0.12x` frame pixels), and `0.0%` on
`<= 128x128` incremental frames. Other secondary passes are small or already
near memory bandwidth: `top_deferred` rescans `0.0%`–`0.5%`, `MG verify2`
`0.0%`–`1.0%`, `is_bimodal_text_safe` `0.0%`–`0.8%` on UI/IDE and `1.7%`–`2.4%`
on photos (`0.22 ns/px` AVX2, skipping `DomBg` quadrants), and AVX2
`filter_alpha_from_bgra` `0.0%` on opaque, `0.6%` on translucent 4K desktop,
and `3.1%` on translucent 4K photos (`0.23 ns/px` AVX2).

Rejected two prototyped quadrant-order alternatives (`Def` and `A6`
`-align-all-functions=6`, 16C/8D, 8C/8D, and 1T `tcache=0`) because row-major
`try_encode_2d` plus `top_row_known_palette` avoids regressing `<= 256`-color
and `Split` tiles while keeping exact wire parity and minimal complexity. Pure
quadrant-first `scan_hybrid_quadrant` with exact raster-order palette merging
(`+0 B` exact wire parity) won `-2.2%` to `-3.3%` (1T) on `photo_3d` but
regressed `warm_4k_diff` (`+6.3%` to `+7.7%` 1T, `0/5`) and `pal_4k` 1/4/8-bpp
(`+19.0%` to `+34.4%` 1T, `0/5`) due to four per-quadrant hash builds plus a
64 KiB scalar LUT remap on `<= 256`-color tiles (`RealHybrid` 1T geomean
`+0.85%` Def / `+0.15%` A6). Shared-table quadrant-order scanning (`q_first`
direct Misra-Gries handoff, no hash rebuild or remap on `<= 256`-color tiles,
solid-quadrant skipping, and generalized `deferred[4]`) still regressed `pal_4k`
1/4/8-bpp (`+2.3%` to `+15.9%` 1T, `0/5` on 1-bpp/8-bpp), `warm_4k_diff`
(`+0.4%` to `+1.6%` 1T), and `motion_4k` (`+0.6%` to `+2.5%` 1T) because
quadrant-order scanning doubles row-stride jumps (`512` half-rows vs `256` full
rows), cuts horizontal runs at `x = 128`, tracks `counts` on `q_first`, re-scans
deferred `Q0` on `Split` tiles via `filter_lossless_leaf`, and still re-scans
`q_ovf > q_first` on combined overflow. Net 1T geomean was `-0.49%` Def /
`-1.04%` A6 on `RealHybrid(16)` and `+0.41%` Def / `+0.48%` A6 across all 23
workloads while adding ~200 lines and changing whole-tile palette index order
(`-2` to `-2,608 B` wire shift).

### Hash-cached Tier-0 scroll probes on `ShadowBuffer`

Evaluated caching 64-bit strip hashes (`22 x 16 = 352` strips, `2.8 KiB` at 4K)
on `ShadowBuffer` so Tier-0 scroll and dense-band probing
(`detect_copy_rects_in_band_with`) reads only `wl_shm` instead of
`wl_shm + shadow`, testing five SIMD hashers (AES-NI, 256-bit VAES, AVX2
`vpmuludq`, 2-way SSE4.2 CRC32C, and AVX2 fold) across 16 single-surface L3-hot
and 4-/8-surface cold-DRAM (`266`–`798 MiB`) workloads on 16C, 8C, 2-NUMA, and
1T `tcache=0`.

Rejected at Phase 0 because Tier-0 is already tiny everywhere and cannot clear
even a `1%` end-to-end ceiling. Because 4K Tier-0 reads only `22.5 KiB` per
buffer (`352` independent 64 B strips with 100% predicted-not-taken branches on
clean strips), out-of-order DRAM MLP keeps the entire Tier-0 loop (`wl_shm +
shadow`) to `1.06`–`2.85 us/f` (`0.27%`–`0.68%` of encode) on single-surface
`unchanged_4k_full`, `4.57`–`8.32 us/f` (`0.51%`–`1.15%`) on 4K typing/cursor,
and `4.03`–`13.90 us/f` (`0.14%`–`1.56%`) on cold-DRAM `multi4`/`multi8` 4K
workloads (with `try_prescreen_compressed_shadow` already skipping Tier-0 on
unchanged dormant compressed shadows). Explicit `clflush` + cross-NUMA checks
confirm reading all `352` `shadow` lines from cold DRAM adds only `3.6`–`3.9 us`
local (`6.3`–`7.1 us` remote NUMA, THP or 4 KiB pages). Because irreducible
`wl_shm` strip loads already take `0.35`–`5.00 us/f`, even a zero-ALU oracle
caps savings at `0.16%`–`1.01%` of encode (`0.6`–`7.5 us/f`); real 64-bit hashes
plus TOCTOU-safe post-Phase-A refresh saved at most `0.04%`–`0.51%` on
cold-DRAM unchanged while slowing typing, cursor, popup, and NT-invalidated
tab-return frames (`4.42 -> 7.65`–`12.60 us/f` on `tab_4k_aba_return`) for
cross-cutting `ShadowBuffer` invalidation and five-backend SIMD complexity.

### SIMD `palette.rs` run-skipping and 32-px dominant-color counting

Evaluated two AVX2/AVX-512 optimizations in
`crates/speshka/src/filtering/palette.rs`:
(1) replacing the 8-px `diff |=` run checks plus `0..7` scalar drain loops in
`try_encode_2d`, `scan_hybrid`, and `finish_translucent_rgb` with `vpcmpeqd` +
`vmovmskps` + `trailing_ones` (with scalar drain, branchless 8 B / 16 B
unaligned splat over-stores, 16-px unrolling, and peeled first-8-px `vptest`
gating), and (2) replacing the exact-verification pass in
`finish_misra_gries_from_counts` with explicit 32-px AVX2 `vpblendw(0x55)` +
`vpacksswb` + `vpmovmskb` + `popcnt` (plus standalone `u32` auto-vectorization
and the former Pass-1 `x + 3 <= tw` tail triple-cancellation).

Rejected both levers at Phase 0. On immediate `vpcmpeqd` + `vmovmskps` +
`trailing_ones` with 8 B over-store (`a2b`), short-run palette workloads
regressed severely across all topologies and alignments (`+82.7%` to `+94.4%`
on `pal_4k_1bpp_2c`/`2bpp`, `+69.0%` to `+78.5%` on `4bpp`, `+32.3%` to
`+40.9%` on `8bpp`, `+10.6%` to `+11.3%` on `pal_4k_aa_text` at 1T `tcache=0`;
`+23.6%` to `+57.6%` at 8C; `+11.5%` to `+42.5%` at 16C) for only `-0.3%` to
`-2.7%` on real 1T web/IDE workloads (flat/mixed at 8C/16C). Baseline
`diff |=` already auto-vectorizes to `vpor` + `vpxor` + `vptest`, where a
predicted-taken `vptest != 0` leaves `x` unchanged so OoO execution speculates
straight into scalar drain; making `x` data-dependent on `vmovd` +
`vpbroadcastd` -> `vpcmpeqd` -> `vmovmskps` -> `not` -> `tzcnt` -> pixel load
creates an unbreakable ~22-cycle loop-carried dependency chain on `2..7`-px
runs (`88.8%`–`94.4%` of `pal_4k_*` runs and `78.2%`–`94.7%` of `photo_3d`
8-px probes). Peeling the first 8-px `vptest` before entering 16-px/8-px
`vpcmpeqd` + over-store eliminated the `pal_4k_*` regression (`-0.5%` to
`-6.9%` at 1T), but because `64%`–`76%` of real UI runs are length 1 and
`~75%`–`80%` of `try_encode_2d`/`scan_hybrid` time sits in hash probes rather
than the vectorized run loop, its marginal real-workload gain was only `0.0%`
to `-0.9%` at 1T (`< 0.5%` in MT, with `+1.9%` `A6` regression on
`hybrid_warm_4k_diff_q85`) for ~100 lines of `unsafe` SIMD and subtle
over-store invariants. Under `-C target-cpu=x86-64-v4`, portable 16-px loops
already compile to `vpord %zmm` + `vpcmpneqd %zmm, %k0` + `kortestw %k0`, while
`vpcompressd` does not fit `try_encode_2d`/`scan_hybrid` because non-background
pixels require exact column indices and raster-order 257th-color bailout.

For dominant-color counting, Phase-0 profiling showed the exact-verification
loop (`finish_misra_gries_from_counts` pass 2) is only `0.0%`–`1.0%` of 1T
Hybrid encode (`0.0%`–`0.7%` at 16C; `0.308 ms/frame` max on
`hybrid_cold_4k_q85`, `0.199 ms/frame` on `hybrid_web_q85`, `<= 0.011 ms/frame`
on IDE/photo). Exploiting `n0 >= n1` (`check1 => check0`), hoisting `check1`,
and using `u32` accumulators in portable safe Rust (later adopted cleanly in
`mg_count_suffix` alongside branchless 16-lane AVX2 Pass 1) already
auto-vectorizes to 32-px AVX2 `vpcmpeqd` + 4x `vpsubd` (`-43.9%` web / `-48.7%`
IDE / `-28.8%` photo isolated), within `0.8%`–`1.5%` of explicit AVX2
`vpblendw` + `vpacksswb` + `vpmovmskb` + `popcnt` (`-45.4%` / `-49.8%` /
`-29.6%`) since 32 px/iter is already L1/L2-bandwidth bound (`<= 0.015%`
full-frame gap). As a standalone change, even combining portable pass 2 with
the former pass-1 tail triple-cancellation (`+644 B` code growth) yielded only
`-0.2%` to `-0.9%` on real 1T Hybrid workloads (`0.0%` Lossless) and disappeared
below layout noise at 8C/16C.

### GP64 `u64`-packed LUT lookup in `decode_palette_8bpp_row_impl`

Evaluated replacing `_mm256_setr_epi32` (`vmovd + 3x vpinsrd (mem)`) in AVX2 and
AVX-512 `decode_palette_8bpp_row_impl` (`crates/speshka/src/filtering/arch/`)
with GP64
`u64`-packed LUT lookups (`2x u32` or `1x u64` index loads, `shlq $32 + orq`,
writing via `4x movq` for `STREAM = false` or `_mm256_set_epi64x` /
`2x _mm_stream_si128` / `4x movntiq` for `STREAM = true`), plus AVX2
`vpgatherdd`, `vmovd + vpunpck`, and 2x-unrolled 16-pixel `setr` variants.

Rejected at Phase 0 because `llvm-mca-19`'s apparent Zen 3/4 `FP45` saturation
(`10.6`–`11.1 cyc/8px` AVX2, `20.6`–`22.1 cyc/16px` AVX-512) is a `3x`
scheduling-model bug (`llvm-mca-19` assigns `RThroughput = 1.50` to memory
`vpinsrd`, whereas direct Zen 3 silicon measurement yields `0.50 cyc/insn` and
`4.01 cyc/8px` for two `vmovd + 3x vpinsrd` chains). The existing AVX2 kernel
already runs at `5.68`–`5.78 cyc/8px` (`4.5 Gpx/s`) on `STREAM = true` and
`6.10`–`6.80 cyc/8px` on `STREAM = false`, whereas GP64 packing increases loop
size from `27`–`28` to `37`–`42` insns/8px and regresses Zen 3 across all
non-DRAM-bound sizes (`+28.9%` to `+36.8%` WB and `+64.5%` to `+72.5%` NT on
`128x128`/`256x256` tiles; `+49.7%` `tw=256` NT, `+46.2%` `tw=128` NT, `+23.9%`
`tw=256` WB, `+15.0%` `tw=255` odd WB on full 4K frames, `0/9` wins; `movntiq`
`+25.7%` to `+48.7%` slower; `1x u64` `+31.9%` to `+71.4%` slower) while also
regressing Skylake (`+15.7%` WB, `+12.8%` NT in `llvm-mca-19`). Under AVX-512,
LLVM auto-vectorizes GP64 `movq`/`zmm` loops into `vpgatherdd` (`+62%` to
`+93%` slower even on Zen 3 and severe under Intel GDS mitigation), and
`8x movntiq` spills to stack (`+13.0%` slower on `skylake-avx512`). Only SSSE3
retains GP64 packing because SSSE3 predates SSE4.1 `pinsrd`. 2x-unrolled 16-px
`_mm256_setr_epi32` gained `-4.8%` to `-7.8%` on WB (`< 0.1%` full-frame) but
regressed `128x128` NT (`+2.1%`) and saved `< 2%` on `256x256` NT (`< 0.08%`
full-frame) for 2x loop code size.

### Tightening `ImagePointer` bounds checks and `ClaimedL1Slot` `ManuallyDrop`

Evaluated hoisting and eliminating surviving safe-wrapper bounds checks across
`ImagePointer` in `crates/speshka/src/filtering/scroll.rs` and `view.rs` plus
converting `ClaimedL1Slot`'s RAII disarm path to `ManuallyDrop` (`+222` net
lines in `scroll.rs`, `-1` `unsafe` block, interleaved `release-lto` `Def` and
`A6` across 21 full-frame workloads and 11 isolated
`detect_copy_rects_with_hints` cases).

Rejected because although it recovered `94%` of the safe-wrapper `wprsd`
`.text` delta (`-15,952 B`), cut panic pads `150 -> 95`, and eliminated
`55.7%` of in-loop panic branches (`585 -> 259`), full-frame interleaved A/B
was flat noise (`Def 1T` Scroll/2D `+1.40%` / ALL `+0.68%`; `A6 1T` `-0.37%` /
`-0.59%`; `Def MT` `+0.10%` / `-0.76%`; `A6 MT` `-2.50%` / `-0.52%`). Isolated
`detect_copy_rects_with_hints` under `A6` improved only `-1.65%` warm /
`-1.18%` cold (`-1` to `-6 us/frame`, `< 0.2%` of a 4K frame), and
`ClaimedL1Slot` runs at most `135` times per frame (`~0.08 us` ceiling,
`< 0.005%`) while requiring `unsafe { ManuallyDrop::take(...) }`.

### Custom `jpegli-YC135` static Huffman tables and `4:2:0` non-fancy upsampling

Evaluated two follow-on levers alongside abbreviated Hybrid JPEG tiles:
(1) replacing the pre-seeded static Annex K Huffman tables with out-of-sample
Laplace-smoothed tables trained on `jpegli-YC135` tiles (2-fold cross-validation
across 5 quality/subsampling presets, comparing both raw-byte-weighted and
equal-per-tile symbol PDFs), and (2) disabling `do_fancy_upsampling`
(`do_fancy_upsampling = FALSE`) during `4:2:0` decoding.

Rejected both. Tile symbol distributions are strongly bimodal between smooth UI
and dense photographic content, leaving JPEG Annex K as the minimax saddle
point: raw-weighted custom tables bloated smooth holdouts `+1.89%` to `+4.47%`
(`283/283` tiles grew at `Q85 4:4:4`) and cropped tiles `+1.86%` to `+5.25%`,
while equal-per-tile PDFs bloated dense photo and web holdouts `+1.93%` to
`+6.69%` (`+7.20%` worst case). Disabling `do_fancy_upsampling` on `4:2:0`
degraded PSNR by `-0.52` to `-0.78 dB`, increased EdgeMAE `+8%` to `+19%`,
pushed `MaxE` to `81`–`92`, broke bit-exact parity with `tj3Decompress8`, and
regressed `128x128` split `Q85` decode `+4.3%`.

### Out-of-line cold fallback, `cold_path()`, and unpeeled `ColorTable` loops

Evaluated three codegen variants while widening `ColorTable` in
`crates/speshka/src/filtering/palette.rs` to 1,024 packed `u64` slots:
(1) outlining collision probing and insertion into a `#[cold] #[inline(never)]`
helper, (2) annotating the inline miss branch with `std::hint::cold_path()`,
and (3) keeping the packed `u64` lookup loop unpeeled instead of peeling the
primary-slot hit check.

Rejected all three in favor of the inline peeled primary-slot check. Outlining
the miss path regressed Hybrid encode `+0.9%` to `+2.1%` from call-clobber
register saves and bloated `try_encode_2d`'s stack frame from `72 B` to `184 B`
(violating the `128 B` `crates/wprsd/tests/asm_invariants.rs` ceiling). Adding
`std::hint::cold_path()` inside the inline `else` branch introduced extra
register spills, and unpeeled packed loops regressed up to `+11%` on `16C`
default builds.

### Splitting lossless and Hybrid tile encoders into separate modules/CGUs

Observed during the `filtering/` file split that moving lossless and Hybrid
tile encoders into separate modules (separate non-LTO codegen units) prevented
LLVM's single-caller force-inlining under non-LTO `--release` builds and caused
`row_sub1_forward_impl` to be outlined inside hot worker loops (caught by
`crates/wprsd/tests/asm_invariants.rs`). Keeping lossless and Hybrid tile
encoding co-located in `crates/speshka/src/filtering/encode.rs` preserves
identical zero-call hot worker codegen across both `--release` and
`--profile release-lto`.

### Exact `LogNorm` row-filter selector and alternate `BandRepRow` Zstd profiles

Evaluated replacing unbounded L1 SAD row-filter selection with an exact
7-instruction Elias-gamma `LogNorm` cost (`sum floor(log2(1 + |r|))` via 2x
`vpshufb` nibble lookups) across all five SIMD tiers, and evaluated `L-2 +
Huffman + MinMatch(7)` and `L1 + Huffman + MinMatch(5)` on stateless
`BandRepRow` tiles against `L1 + Huffman + MinMatch(7)`.

Rejected `LogNorm` because the extra 7 vector instructions per predictor
regressed encode `+7.3%` to `+10.3%` MT and `+12.9%` to `+17.2%` 1T across
photo, web, and IDE corpora. It was strictly dominated by 3-op outlier-capped
`ClipSad(8)` (`sum min(|r|, 8)` via `vpabsb + vpminub + vpaddb`), which saved
more wire (`IDE6 -5.69%` vs `-3.65%`, `WEB14 -1.12%` vs `-0.98%`, `PHOTO8
-0.06%` vs `-0.02%`) at `~0%` to `-1.5%` faster encode without recalibrating
`LitOnly` pre-gate thresholds.

Rejected both alternate `BandRepRow` Zstd profiles in favor of reusing `L1 +
Huffman + MinMatch(7)` (`CompressorWorkerState::compress_bytes`). `L-2 + Huffman
+ MinMatch(7)` bloated text wire (`IDE6 +1.07%`, `WEB14 +0.33%` lossless /
`+0.50%` to `+0.54%` hybrid) and regressed 1T decode (`IDE6 +2.90%`, `WEB14
+0.58%`; `218` to `414 Mbps` 1T breakeven). `L1 + Huffman + MinMatch(5)` saved
only `-0.73%` on `IDE6` at `+9.13%` 1T decode and `+3.40%` 1T encode (`42 Mbps`
breakeven) while regressing `WEB14` on wire (`+0.21%` lossless / `+0.33%` to
`+0.36%` hybrid), 1T encode (`+2.53%`), and 1T decode (`+1.41%`).

### Alternative tile scan orders, trained `ZDICT`, static `CCtx`, and `BandRepRow` `CDict` tuning

Evaluated full-tile transpose, fixed-height column strips, space-filling scan
orders, strict-background band splits, `ZDICT_trainFromBuffer`, run-overlap SCS
packing, per-worker `ZSTD_initStaticCCtx`, and `CDict` matchfinder/probing
variants in `crates/speshka/src/filtering/band_dict.rs` and
`crates/speshka/src/filtering/band_reprow.rs`.

Rejected non-`BandRepRow` scan orders and trained `ZDICT`: full-tile transpose
bloated `IDE6` (`Col_None +4.50%` at `+40.6%` encode / `+52.0%` decode;
`Col_Adap4 +31.14%`, `-0.86%` photo at `39` to `88 Mbps` 1T); fixed-height
strips (`H = 8..32`) depended on a 1-px font pitch resonance (`H = 17` `-7.98%`
vs `H = 16` `-0.01%`); serpentine, block, Morton, and Hilbert curves (`-7.76%`
to `+57.77%` `IDE6`) all trailed row-major `None`; strict-background `Band_Col`
(`-7.40%`) and `Band_Pad` (`-8.95%`) broke on 1-px indent guides and
multi-background panes; stateless `SkipBgCol` (`-5.40%` to `-7.15%`, `75` to
`132 us` scatter/gather), `ModalRow` (`100.6 us` forward), and 8-bpp `Palette`
`Band_Col` (`+0.67%` to `+26.85%` on IDE, `-0.247%` web frame ceiling) were
strictly dominated. Trained `ZDICT_trainFromBuffer` built `24x` to `63x` slower
(`55` to `186 ms`) for only `-0.47%` to `-9.64%` with `+0.34%` to `+3.11%`
mismatch bloat, and suffix/prefix run-overlap SCS (`SCS_Runs`,
`MaxGain_OverAdded`) added only `-0.18` to `-0.78 pp` compared to greedy De
Bruijn stream-adjacent path cover (`-4.84` to `-7.70 pp`).

Rejected `ZSTD_initStaticCCtx` (`1,529 KiB`/worker = `23.89 MiB` across 16
workers) because it produced only `-0.71%` noise (`3.490 -> 3.465 ms` across 120
mixed cycles) and failed with `-64` (`ZSTD_error_memory_allocation`) on
`ZSTD_compressSequencesAndLiterals` (`compress_literal_only`). Also dropped dead
`ZSTD_c_enableDedicatedDictSearch` (`DDS`) settings from the WAN `CDict`
profile: in `libzstd 1.6.0`, `ZSTD_dedicatedDictSearch_isSupported` requires
strict `hashLog > chainLog`, so `h17 c18` / `h16 c17` silently disabled `DDS`,
fell back to SIMD Row Match Finder (`910 KiB`), and dropped auto-attach above
`32 KiB`, whereas true `DDS` (`h19 c18`) costs `3.34` to `3.85 MiB`/dict;
keeping RowMF (`ZSTD_lazy`, `hashLog = 17`, `searchLog = 4`, `minMatch = 4`)
with explicit `ZSTD_dictForceAttach` captures the full WAN win.

Rejected `CDict` tuning and probing dead ends: `ZSTD_dfast` reduced tables
regressed web `1T`/`MT` `+5.8%` to `+27.4%` for `< 0.6 pp` wire; `ZSTD_fast h16`
(`526 KiB` CDict) spilled 512 KiB L2 (`+9.11%` MT on `WEB5` vs L2-resident `398
KiB` `h15 m7`); `h15 m6` and `h14 m5` were dominated (`h14 m5` collapsed `IDE6`
`-75.4% -> -57.3%`); running `h15 m7` on the shared `ZSTD_CCtx` regressed `IDE6`
MT encode `+60.6%` to `+81.9%` via `ZSTD_cwksp_clean_tables` `memset`s (fixed
with a lazy dedicated `dict_cctx`); lowering `BAND_DICT_MAX_SEED_TILES` `48 ->
32` bloated `web_docs_4k` `+17.8%`; a `9 KiB` stack `raw_sg` pre-cache slowed
scoring `+3` to `+6 us`; `MAX_SCORE_BG_L1 = 96` caused false detaches on
multi-section `stripe.com`; expanding sampling to `16x128` (`MAX_COLS_PER_TILE =
8`) diluted sibling overlap below `40%` (losing `-37.8%` reuse); per-tile `bg_l1
<= 16` regressed `IDE6` (`-75.4% -> -58.7%`) while `<= 48` missed low-gain
webpages; skipping `is_sel_s8_text` in `FastAttached` or using unstratified
1-tile `FastPool` caused false detaches on `stripe`/`nytimes` and false `0.917`
matches skipping `light_ide` dict builds; permanent `12 MiB` `seed_scratch`
retention was superseded by single-allocation `OwnedSeedTiles`; calling
`is_sel_s8_text_with` directly in `SampleSurfaceColsVisitor` outlined
`scan_sel_s8_row_pair_impl` in `crates/wprsd/tests/asm_invariants.rs`; and
`#[cold]` on `maybe_select_alt_dict_by_bg` compiled multi-dict probes for `-Os`
size instead of keeping `#[inline(never)]`.

### Per-tile unimodular `SL(3, Z/256Z)` color pivots

Evaluated per-tile color transforms beyond `SubGreen` across `88,820` bit-exact
checks: single-pivot `{SubG, SubR, SubB, Identity}` and six two-op chain shears
including the minimum-spanning-tree shears `Ch_RGB = (B-G, G-R, R)` and `Ch_BGR
= (B, G-B, R-G)`.

Rejected because 4-pivot selectors (`SelSp4`) regressed real web (`+0.29%`) and
`IDE6` (`+0.17%`), while the cleanest regression-free subset (`SelMST3` over
`{SubG, Ch_RGB, Ch_BGR}`) saved less than `1%` across every corpus (`-0.69%`
`photo_3d`, `-0.88%` `web_UI5`, `-0.36%` `RichWeb9`, `-0.97%` `IDE6` at `L-2`;
`-0.30%` to `-0.92%` at `L1`) while adding `+2.0 us/tile` selector scan, `+0.7
us` forward / `+1.0 us` inverse SIMD work, 2 wire header bits, and
multi-architecture decode kernels.

### `StripRans` geometry, escape unpacking, selectors, and non-LZ77 entropy alternatives

Evaluated strip geometry, escape-byte unpacking, online selectors, and
alternative non-LZ77 codecs while designing `LeafPayload::StripRans`
(`crates/speshka/src/filtering/strip_rans.rs`).

Rejected `16B` (16-band) and `8B-Paired` (even/odd interleaved rows) against
sequential 8-band `8B-Seq`: `16B` doubled cold top-row prediction resets, giving
up `0.69 pp` on `PHOTO8` (`-10.64%` vs `-11.33%`) and `1.35 pp` on `WEB_RICH9`
(`-4.14%` vs `-5.49%`) without matching 128-bit `8x i16` SSSE3/NEON/WASM SIMD
registers, while `8B-Paired` slowed AVX2 decode `-11%` to `-14%` (`848` vs `962
MB/s` on `photo_camera1`) from cross-lane permutes at identical wire size. For
escape unpacking, `CtzLoop` collapsed `-40%` to `-44%` under adversarial escape
rates (`609 -> 542 MB/s` at `50%` to `88%` escapes), `Guarded8Vpshufb` hit a
`-25%` branch-misprediction cliff at `13.2%` escapes (`679` vs `910 MB/s`),
`AlwaysVpshufb` lost `5.2%` on `0%`-escape photos (`272.9` vs `259.5 us`), and
`Hybrid1OrVpshufb` added a second branch (`298.0` vs `287.9 us` at `13.2%`);
kept `Guarded32Vpshufb` (`1,010 MB/s` at `0%` escapes and `>= 910 MB/s` across
`0%` to `88%`).

Rejected alternate `StripRans` selectors: photo-only `sg <= 0.05` left `-3.3 pp`
of `WEB_RICH9` savings uncaptured (`-1.23%` vs `-4.55%`); direct BGRA 4-strip
MED probing took `40.22 us/tile` (`~10x` slower) and regressed `IDE6` `+5.89%`
to `+11.87%`; post-`Adap4` selection wasted `40` to `60 us/tile` (`~10%` to
`15%` `PHOTO8` encode CPU); and encoder `min_dim = 32` gained only `0.00` to
`0.01 pp` oracle wire while paying `143 B` fixed framing on tiny crops (wire
decoder still accepts `32..=256`).

Also rejected twelve literature entropy/predictor alternatives:
diagonal-wavefront AVX2 `MED` (`345` to `356 us/tile` scatter/gather; `44.9 us`
idealized pre-skewed vs `18.9 us` 16-band / `37.4 us` 8-band paired); 9-bit
`YCoCg-R` (`-9.23%` `PHOTO8`) and `RCT` (`-12.39%`), both trailing 8-bit
`SubGreen` (`-13.47%`) at half SIMD width; adaptive Golomb-Rice (`-3.03%`
`PHOTO8`, `+93.16%` `WEB14`, `+386.05%` `IDE6` from its 1-bit zero floor);
direct 256-symbol 4/8-context rANS (`1.2` to `2.4 KiB` headers and `1/1024` tail
starvation bloating `WEB_RICH9` `+9.53%` / `+14.90%`); JPEG-LS adaptive bias
(`-9.77% -> -9.52%` `PHOTO8`, `+14.13% -> +23.50%` `WEB14`); extra vertical
non-`W` predictors (`-0.82%` `PHOTO8`, `+1.84%` `IDE6` from 3-bit tags); 4x48
KiB multi-block `LitOnly` (`-0.15%` `PHOTO8`); palette header compression
(`0.301%` `WEB14`, `0.025%` `IDE6`); `LZ4` (`fast=4` matched `Zstd L-7 NoHuf`
encode at `1,367` vs `1,377 MB/s` for only `-0.32` to `-0.44 ms` 8C decode at
the cost of a new wire tag and dependency); and `2D-LZ77`/`FSST`, `BWT`, and
`QOI`.

### High-bandwidth `FastLink` uncompressed tiles, `CDict NoHuf`, and Zstd level sweeps

Evaluated high-bandwidth `FastLink` policies (`vsock://` and `>= 10 Gbps` links)
in `crates/speshka/src/sharding_compression.rs` and
`crates/speshka/src/filtering/encode.rs` over real `AF_UNIX`, `TCP_LO`, and
modeled `10G`/`25G` transports.

Rejected `EncodedBytes::Uncompressed` (`predictors = None`) on photo and
`LitOnly` tiles. Although 1T `AF_UNIX` dropped `-71.4%` to `-78.8%`, under
production `16C/8D` parallelism uncompressed 4K photo wire exploded `3.5x` to
`4.2x` (`5,144 -> 21,415 KB/f`) into `192 KiB` payloads exceeding glibc's `128
KiB` `M_MMAP_THRESHOLD`, triggering ~256 `mmap`/`munmap` TLB shootdowns per
frame plus single-thread socket copy saturation (`PHOTO8/4k`: `+38.6%` at `10G`,
`+33.3%` `AF_UNIX` p50, `+92.1%` `TCP_LO` p50). Routing low-LZ tiles to `LitOnly
HUF4X` (sub-128 KiB tiles, zero `mmap` storms) flipped `PHOTO8/4k` to `-22.9%`
`AF_UNIX`/`TCP_LO`, `-28.0%` `10G`, and `-36.6%` `25G`. Uncompressed
`BandRepRow`/`Palette` and `AllUncomp` ballooned wire `6x` to `11x` (`+27.7%` to
`+114.9%` at `10G`, `+12.1%` to `+42.6%` loopback), and skipping `BandRepRow` or
`Adap4` regressed both wire (`+31.0%` to `+42.4%`) and 8T decode (`+17.9%` to
`+39.1%`).

Rejected `CDict + NoHuf` (`2.29x` to `2.52x` wire on `IDE6` and slower CPU,
`3.69`/`3.55 ms` vs `3.52 ms` for LAN `CDict L1 Huf`) and skipping `CDict`
(`3.78x` to `4.76x` wire, `+16.2%` CPU at `L-5`). On stateless tiles,
`FAST_LINK_ZSTD_LEVEL = -5` with preserved `MinMatch(7)` beat default `MinMatch`
by `-6.9%` to `-20.8%` (`WEB14 AosZstd` `7.81` vs `9.86 ms`), beat keeping
Huffman on `BandRepRow` (`+2.1%` to `+9.0%` `IDE6` decode), beat `L-3` (`+5.0%`
to `+11.5%` slower), and beat `L-7` and `L-15` (`+208` / `+731 KB/f` `WEB14`
wire; `L-15` regressed `10G` `+5.9%` and `TCP_LO` `+8.1%`). Running
`pre_probe_strip_rans` on `FastLink` wasted 12-row pre-probes (`PHOTO8/4k` MT
CPU win dropped `-44.3% -> -32.2%`), and tightening `use_fast_link_literal_only`
from `sg <= 0.10` to `sg <= 0.005` leaked ~15% of photo tiles into `L-5 NoHuf`
(`+318 KB/f` `PHOTO8/4k`, flipping `WEB14` `10G` `-2.9% -> +3.5%`).

### Untiled cross-tile coalesced dirty rects (`w * h <= 65,536`)

Evaluated coalescing adjacent uncached cropped rects across `256x256` tile
boundaries up to `w * h <= 65,536` in `crates/speshka/src/filtering/phase_a.rs`
and `tile_cache.rs`.

Rejected because merging 4 to 5 cropped tiles into one wide strip (`892x44`)
collapsed Phase-B multi-core parallelism on `editor_cursor_highlight_6f` (`+64%`
to `+117%` MT decode and `+10%` to `+27%` MT encode across `IDE6`, `WEB14`, and
`PHOTO8`, plus `+11.6%` to `+11.8%` 1T decode on `IDE6` as merged strips
exceeded 256 palette colors). On `PHOTO8 scroll_smooth_dy48_10f`, merging 15
`256x48` tiles into 3 `1280x48` strips bloated wire `+8.89%` (`+11.6 KB/f`), MT
encode `+14.0%` to `+23.1%`, and MT decode `+18.6%` to `+28.4%` by breaking
`Palette`, `StripRans` (`tw <= 256`), and predictor locality. Existing 8-byte
`TileRect` headers, intra-tile quadrant merging, and `Strip1D` already cover
small damage cleanly.

During hintless Stage 4 2D `CopyRect` tuning in
`crates/speshka/src/filtering/scroll.rs`, unscreened or coarse 8-bin (`v >> 5`)
pre-screen prototypes and leaving `fused_vert` enabled on narrow panes also
regressed `tab_switch_aba` `+44.8%` to `+240.1%` and `popup_open` `+21.3%` to
`+195.6%`; superseded by the 32-bin (`v >> 3`) histogram pre-screen, AVX2 8x
downsampling, and `sr.w * 2 >= width` `fused_vert` gate.

### Quarter-pel bilinear `CopyRect` and additive mod-256 `DeltaCopyRect`

Evaluated shadow-tracked quarter-pel bilinear `CopyRect` paired with additive
mod-256 residual tiles (`SubGreen + None + zstd -1`) across 6-frame
fractional-DPR (`1.25x`/`1.50x`) and bilinear-scroll sequences against the real
`speshka` codec.

Rejected because single-step gains disappeared across consecutive frames and
against `BandRepRow + StripRans + Palette + Zstd`. Multi-frame double-bilinear
blur collapsed strict lossless (`dz = 0`) to `1.17x` to `1.79x` (`1.25x` to
`1.41x` on realistic `1.25x`/`1.50x` HiDPI downscaling, where QPel beat integer
`CopyRect` by only `2.4%` on `IDE6`). Deadzone `dz = 2` was larger than existing
Hybrid `Q85` on 5/6 `PHOTO8` fractional-DPR cases (`0.57x` to `0.81x`) and
larger than `Q90` on 4/6 (`0.82x` to `0.99x`), with wire bytes climbing
monotonically from `f1` to `f5` (`129 -> 513 KiB` on `dpr1.50_dy-16.50`), while
the dithered-scroll win is already captured (`-97.5%` to `-98.4%` wire) by
Hybrid `+-2` LSB dither suppression inside existing integer `CopyRect` without a
wire-format break, a second `33 MiB` shadow buffer, or read-modify-write
non-streaming decode.

### Hybrid JPEG block-level AQ, protective per-tile `Q`, fixed `64x64` split, and decode iterations

Evaluated four quality-focused Hybrid JPEG proposals and intermediate guillotine
implementations in `crates/speshka/src/jpeg_dqt_shim.c` and
`crates/speshka/src/filtering/encode.rs`.

Rejected block-level adaptive quantization (`jpegli_AQ`, `fastJND_AQ`,
`gentleAQ`): pushing AC deadzones above `1.0` to `2.5` zeroed real edge
coefficients, regressing iso-wire PSNR `-0.91 dB`, pushing global `MaxE` from
`36 -> 70` (web) / `24 -> 62` (4K) / `29 -> 47` (photo), worsening `EdgeMAE`
`+18%`, and costing `2.5x` to `3.7x` CPU (while pushing 3-table `jpegli` `MaxE`
from `82 -> 117`). Kept static `0.59` AC zero-bias at iso-wire `Q91` (`+0.52 dB`
web / `+0.39 dB` photo PSNR, `+0.0105` `SSIM_min`); keeping
`DEFAULT_JPEG_QUALITY = 90` with `0.59` zero-bias regressed PSNR `-0.12` to
`-0.14 dB` and `EdgeMAE` (`2.174 -> 2.230` web). For trellis quantization, full
DP (`TrelFull`, `2.5x` slower for `<= 0.19%` gain), 2-pass Huffman trellis
(`+55%` to `+62%` encode time for `<= 0.55 pp`), and enabling `TrelFast` on LAN
(doubling JPEG encode `0.68 -> 1.57 ms` 16T web / `2.07 -> 4.79 ms` photo) were
rejected in favor of WAN-only 1-pass `TrelFast`.

Rejected protective per-tile JPEG `Q` (both hand rules and 5-feature LOOCV
Ridge): after `TextSafe` filters clean UI, worst remaining JPEG tiles split
across noisy web edges and ultra-flat gradients, so hand rules (`+7.9%` to
`+30.8%` JPEG bytes) and LOOCV Ridge (`+4.0%` to `+12.3%`) trailed uniform `Q92`
and static `Q91` with `0.59` zero-bias (`+0.8%` JPEG) while adding `113` to `256
us/tile` scalar scan cost. For `4:2:0` chroma-bleed rescue, exact BT.601
`cbcr2x2 >= 48` needed per-pixel multiplies for identical quality to
zero-multiply `uv_341_269` (`38.89` vs `38.88 dB` web, `38.78` vs `38.78 dB`
photo), `uv_360_284` lost `-0.13 dB` (`MaxE 63 -> 68`), `cg2x2 >= 96` missed
red/blue bleed (`-0.15 dB` photo, `MaxE 50 -> 56`), and `cg2x2 >= 80`
over-promoted with no photo PSNR gain.

Rejected fixed `64x64` 4-quad splits and alternate guillotine caps: ungated
`64x64` triggered `408/1,574` sky/bokeh false positives on `photo_3d` (`+37.32%`
wire), and edge-gated `64x64` trailed 1-cut guillotine (`Guil8`/`Guil16`) on
wire (`-5.61%` vs `-7.93%` web, `-9.29%` vs `-16.29%` 4K). Tile-level
`MAX_SPLIT_SUBTILES = 4`, per-quad `cap4`, dense 1/2-row scans (`s1`/`s2`), and
`grid = 8` on `4:2:0` (misaligned with 16-px MCUs, raising Cat-2 `MaxE` `61 ->
76`) all trailed `cap8` + 4-row stride + `grid = 8`/`16`. In the guillotine
pipeline, omitting `TextSafeHighDomBg` regressed `IDE6` 1T encode `+4.02%` to
`+4.20%`; stock `jpeg_read_scanlines` regressed `WEB14` 4K decode `+11.75%` 1T /
`+7.55%` MT; and stack-buffered AVX2 `4:2:0` fancy upsampling with write-back
`vmovdqu` regressed 8D MT decode `+18.4%` to `+39.0%` from STLF stalls and RFO
traffic before being replaced by register-only `wprs_horiz_fancy_avx2` +
64B-aligned `vmovntdq` + `sfence` (`-5.80%` to `-11.24%` MT decode).

### Cost-aware L1 tile-cache eviction and 1 MiB `malloc_trim(0)` threshold

Evaluated decode-cost-weighted L1 eviction (`cost_t0`), combined cost+thrash
(`both_t0`), and a `1 MiB` glibc trim threshold (`lru_t1`) in
`crates/speshka/src/filtering/tile_cache.rs` across 12 multi-tab workloads at 1T
and 8T.

Rejected cost-aware L1 eviction because pure cost weighting gave `-3.6%` to
`+3.5%` at 1T while regressing `hyb_256m_4tab` `+12.2%` at 8T, and combining it
with the EWMA thrash guard (`both_t0`) performed strictly worse than the thrash
guard alone on every workload (`+6.2%` to `+18.7%` regressions). Kept the EWMA
thrash guard alone (`-16.5%` to `-31.2%` on thrashing multi-tab sets). Also
rejected trimming glibc after every `1 MiB` freed because steady-state 8T
eviction stalled `+7.8%` to `+18.2%`; raising `L1_TRIM_OS_MIN_BYTES` to `16 MiB`
eliminated those stalls (`+0.4%` to `+2.4%`) while still reclaiming `111` to
`118 MiB` RSS on cache clear, resize, or disable.

### SVT-AV1 tuning knobs and CPU ROI delta-QP maps

Evaluated SVT-AV1 `fast_decode = 1`/`2`, `max_qp_allowed = 56`, `over_shoot_pct
= 100`, lowering default preset below M11, and feeding 64x64 `TextSafe`+cursor
ROI delta-QP maps (`enable_roi_map` + `ROI_MAP_EVENT`) to vendored SVT-AV1 4.2.0
(`crates/wprsd/src/svt_av1_shim.c` and `crates/wprsd/build.rs`).

Rejected `fast_decode = 1`/`2` because it produced byte-identical frame sizes
and identical PSNR across 360p/1080p/4K photo, web, and IDE runs at M8 and M11
with no consistent decode gain. Rejected `max_qp_allowed = 56` (`+35.84%` wire
overshoot and `+14.6%` slower encode on 4K web), `over_shoot_pct = 100` (`-0.26`
to `-0.29 dB` PSNR from stronger VBV braking vs `u25_o25_q10_63`), and lowering
default preset below M11 (`~3.5x` slower encode: `10.7 -> 35.2 ms` 1080p, `38.0
-> 138.0 ms` 4K, breaking 60 Hz budgets; `MIN_ENC_PRESET = 7` is unlocked only
for explicit opt-in).

Rejected CPU SVT-AV1 ROI delta-QP maps on two grounds. First, in SVT-AV1 4.2.0
(`rc_process.c`), `svt_aom_setup_segmentation()` runs only under `AOM_Q`
(`CQP`/`CRF`), making ROI maps a complete silent no-op in production RTC CBR
(`8/8` bit-identical across M8/M10 6/12 Mbps on 4K mixed desktop clips). Second,
switching to `AOM_Q` breaks interactive ABR (`target_bit_rate` and
`RATE_CHANGE_EVENT` are ignored, and zero-latency capped-CRF at `8000 kbps`
still emitted `10,661.6 kbps` with a `514.5 KB` keyframe spike), forces
`pic_bypass_encdec = 0` (`+4.9%` to `+12.5%` encode slowdown, `+6.1%` to
`+12.1%` inter frames), and loses `-0.43` to `-0.76 dB` overall Y PSNR (`-0.98`
to `-1.13 dB` photo PSNR) for `+0.82` to `+1.89 dB` text PSNR. By contrast, GPU
Vulkan Video emits a zero-extra-read `r8i` text-edge delta-QP map directly
inside `crates/wprsd/src/server/vulkan/shaders/bgra_to_nv12.comp` for
`VK_KHR_video_encode_quantization_map`.

### CPU `yuv::bgra_to_sharp_yuv420` and `yuv::yuv420_to_bgra_bilinear`

Audited `yuv 0.8.21`'s `bgra_to_sharp_yuv420` for CPU SVT-AV1
(`crates/wprsd/src/video/svt_av1.rs`) and `yuv420_to_bgra_bilinear` for `rav1d`
decode (`crates/wprsc/src/video/rav1d_dec.rs`).

Rejected `yuv::bgra_to_sharp_yuv420`: the module is pure-scalar
(`#![forbid(unsafe_code)]`), executes `65,536` `powf()` calls and allocates
`49.8 MiB` per 4K frame, computes only a single non-iterative top-left weighted
box average with zero luma refinement, truncates instead of rounding (`-1` bias
on `254/256` flat sRGB colors), and silently drops the bottom 1 to 2 rows on
tight sub-rects via `chunks_exact`. Kept `yuv::bgra_to_yuv420` (`Balanced`) on
CPU while enabling 2-iteration GPU SharpYUV in
`crates/wprsd/src/server/vulkan/shaders/bgra_to_nv12.comp`, which cuts
linear-luminance RMSE `2.7x` to `3.7x` and raises linear-RGB PSNR `+1.8` to
`+7.9 dB` on colored IDE text while remaining bit-identical on smooth gradients
and monochrome text. Also rejected `yuv::yuv420_to_bgra_bilinear` because its
`[9,3,3,1]/16` and `[3,9,1,3]/16` pairing shifts center-sited `4:2:0` chroma by
1 full luma pixel top-left and inverts vertical U/V weights on the scalar right
edge.

### `wasm32 +relaxed-simd` browser decode

Evaluated `wasm32 +relaxed-simd` (Rust `relaxed_laneselect` / `relaxed_swizzle`
plus Clang `-mrelaxed-simd` on C `libzstd`) against baseline `wasm32 +simd128`
in `crates/speshka/src/filtering/arch/wasm_simd128.rs` across 8 full-frame
fixtures on Node v22 (V8, 15-round interleaved median).

Rejected because `+relaxed-simd` measured `0.979x` to `1.025x` vs baseline
`+simd128` (geomean `1.000x`, `-23 B` raw / `-4 B` gzip) while dropping browsers
without Relaxed SIMD. Kept baseline `wasm32 +simd128` (`1.17x` to `4.75x` faster
than scalar) plus `wasm-opt -O4` (`-9.1%` raw / `-2.4%` gzip size at `0.996x`
geomean throughput).

### Hot-path `unsafe`-to-safe rewrites rejected by `asm_invariants` and `objdump`

Evaluated converting five hot SIMD/buffer helpers to safe slice or `Option`
abstractions (`rustc 1.98.1`, `x86-64-v3`), gated on
`crates/wprsd/tests/asm_invariants.rs`, `crates/wprsc/tests/asm_invariants.rs`,
and `objdump` disassembly diffs.

Reverted all five: (1) `chunks_exact_mut(tw)` in `scan_hybrid` and
`try_encode_2d` (`crates/speshka/src/filtering/palette.rs`) added `+1` panic
call, `+16 B` stack frame, and `+5` to `+7` stack ops on all 4 symbols; (2)
`split_at` in `screen_and_diff_row_band_{aes,vaes256}` added `+2` panic/bounds
calls and `+76` to `+108 B` across all 8 AVX2/AVX-512 symbols; (3) safe-slice
loops in AVX2 `row_sub{3,up3}_inverse_impl` saved zero `unsafe` blocks
(intrinsics still require `unsafe`) while bloating all 4 `UnfilterAosZstdRows`
instantiations `+178` to `+317 B` and up to `+31` stack ops; (4)
`Option<RowTileHasher>` replacing `MaybeUninit<RowTileHasher>`
(`crates/speshka/src/filtering/tile_hash.rs`) turned all 10
`copy_and_absorb_band_rows` instantiations non-leaf (`+88` to `+136 B` stack
frame) and bloated `diff_and_update_active_band_{vaes,aes}` `+530` to `+587 B`
(`+17` to `+48` stack ops); and (5) safe `BufferPointer::first_chunk` /
`RowDiffKernel` scroll-probe signatures bloated
`detect_copy_rects_after_tier0_impl` `+1,160` to `+1,944 B` (`+46` to `+130`
stack ops, non-leaf).

Also avoided four sub-experiment codegen traps:
`off.checked_add(CACHE_LINE_BYTES)` in `CopyStridedRowsStream` doubled the
prefetch loop (`4 -> 8` insns/iter, regressing scroll decode `+8.3%` to
`+20.8%`; replaced by pre-loop `len_bytes.min(isize::MAX as usize)`); AArch64
NEON `vbslq_u8` with constant alpha lowered to 4x `tbl` + 3 `mov` (`10.03 cyc/64
B` on N2/V2; replaced by `bic.4s` + `orr.16b`); safe `as_chunks::<48>` +
`bytemuck::cast` on 3-byte-strided AVX-512 loops emitted magic divides and `192
B` stack spills; and `disp(%reg)` folding on `_mm256_stream_si256` is blocked by
`llvm.x86.avx.movnt.dq.256`.

## Intentionally Not Tried (Low Expected Ceiling / Unfavorable Tradeoff)

### Fusing `decode_palette_tile` bounds validation into LUT expansion

Idea: Remove the upfront `validate_palette_indices` pass on `< 256`-color
palettes and check index bounds inline during LUT expansion.

Not tried because `256`-color palettes already skip validation completely
(`crates/speshka/src/filtering/palette.rs`). For `< 256` colors, the upfront
SIMD validator
scans `<= 64 KiB` of L2-hot bytes immediately after Zstd decompression (`< 1%`
decode ceiling), while fusing bounds checks into LUT expansion either dirties
live `wl_shm` or cache-slot memory before rejecting corrupt wire data or
duplicates checked/unchecked SIMD decode kernels across five backends.

### Decode-side `CacheHit` CCX/L3 work-stealing affinity on `wprsc`

Idea: Partition `resolve_hits_worker_with` / `blit_hits_worker_with` blits
deterministically by `tile.y` or `slot_id` across decode workers with
cache-line-aligned work-stealing buckets (mirroring encode-side Phase A->B
affinity).

Not tried because unlike encode Phase A->B (where the same core writes a tile to
L2 and re-reads it microseconds later), `CacheHit` resolutions occur frames or
seconds later after intervening work has churned private caches;
`tab_4k_aba_return` decode is already `~0.88 ms/frame` total, and
`ClientTileCache` now uses compressed S3-FIFO L2 + optional raw L1 (where L2
hits decompress payloads rather than blitting raw buffers).

### Receive-side zero-copy `rkyv::access` on `Object` and `DataToTransfer`

Idea: Pass zero-copy `rkyv::access` views directly across Wayland request/event
handlers instead of deserializing owned messages (framing already uses
`rkyv::access` for zero-allocation validation and transport-lane peeking, then
deserializes into owned types).

Not tried because small Wayland `Request`/`Event` messages are tiny and off the
pixel hot path (`_int_malloc`+`_int_free` are `~0.25%` of total CPU), while
`Archived<T>` types would leak across handler signatures. Large clipboard
`DataToTransfer` payloads are already handled via `<= 64 KiB` chunked streaming
(`DATA_TRANSFER_CHUNK_BYTES`) in the prioritized `write_loop`, and the send side
already reuses a persistent `AlignedVec` via `rkyv::api::high::to_bytes_in`.

### Hot-loop micro-optimizations screened out by `llvm-mca` and Cachegrind

Idea: Apply four local hot-loop micro-optimizations surfaced during an
`llvm-mca-19` (`znver3`/`znver4`/`skylake`) and Valgrind Cachegrind audit:
(1) `3x32 B` packed stores (`4x vperm2i128` + `3x vpalignr`) in AVX2
`bgra_to_subgreen_bgr3::<false>` (`crates/speshka/src/filtering/arch/avx2.rs`),
(2) 2x unrolling of
AVX2 `select_and_filter_row` (`64 B/iter`), (3) branchless `still_solid`
tracking in `copy_and_absorb_band_rows`
(`crates/speshka/src/filtering/tile_hash.rs`), and
(4) replacing the per-row indirect predictor jump table in
`unfilter_aos_zstd_rows` (`crates/speshka/src/filtering/decode.rs`).

Not tried because static port-pressure and branch-cost ceilings fail the
complexity bar. In `llvm-mca-19`, `3x32 B` stores in `bgra_to_subgreen_bgr3`
cut simulated throughput only `-6.5%` on `znver3` (`8.11 -> 7.58 cyc/32px`) and
`-6.9%` on `znver4` (`10.84 -> 10.09`) by shifting saturation from store ports
to FP shuffle ports (`97.4%` resource pressure, `< 0.2%` 1T lossless encode
ceiling), and 2x-unrolled `select_and_filter_row` saves only `-0.3%` (`6.26 ->
6.24 cyc/32 B`) because `FP0`/`FP1` (`vpsadbw` + shuffles) are already
saturated. In Cachegrind, `if !h.still_solid` mispredicted `32.7k` times
(`12.2%`) across four 4K tab switches (`~40 us/frame`, `< 0.3%` MT / `< 1.0%`
1T Phase A), while running the solid check unconditionally costs `+6.3%` ALU
(`5.09 -> 5.41 cyc/64 B`) on the non-solid majority. Finally, while
`unfilter_aos_zstd_rows`'s predictor jump table accounts for `89%`–`91%` of
Lossless/Incremental indirect branch mispredicts (`10.0k`–`18.5k` `Bim`, `~23%`
rate), total cost is only `~14 us/frame` (`< 0.5%` 1T decode) and branchless
evaluation would waste work across all four predictors.

### Persistent disk-backed L2 tile cache

Idea: Persist `ClientTileCache` L2 entries to disk across client restarts and
reboots.

Not tried in favor of the reconnect-persistent RAM S3-FIFO L2 cache
(`TileCacheResumeToken` with bounded WAL rollback in
`crates/speshka/src/filtering/tile_cache_wal.rs`). Disk persistence introduces
storage latency jitter, encryption-at-rest and multi-user isolation risk for
cached screen pixels, and stale-file lifecycle management for limited gain over
in-memory reconnect resumption.

### Opt-in `--mode visually-lossless` (`NEAR=1` `StripRans`)

Idea: Add a closed-loop `NEAR=1` quantization mode inside `StripRans` for users
who want smaller wire than `--lossless` without 8x8 DCT ringing.

Not tried in production because although closed-loop `NEAR=1` on non-wrapping
`YCoCg-R` reached `4.34 bpp` (`47.50 dB`, `MaxE = 3`, `-46.9%` vs lossless on
`PHOTO8`; applying `NEAR >= 1` to 8-bit wrapping `SubGreen` fails
catastrophically at `15.72 dB` / `MaxE = 255`), Hybrid `Q91` JPEG (`~1.75 bpp`)
is already `2.5x` smaller and variance-gated `NEAR=1` (`g >= 12`) loses most
wire savings (`6.40 bpp`), leaving too narrow a niche for another wire codec
mode.

### Native `4:4:4` hardware video encode/decode

Idea: Negotiate native `4:4:4` chroma hardware video streams over Vulkan Video
to avoid `4:2:0` subsampling on desktop content.

Not tried because today only NVIDIA proprietary drivers expose `4:4:4` HEVC over
Vulkan Video (no AMD RADV, no Intel ANV, no AV1, no H.264 HW decode, and
fragmented DMA-BUF FourCC support), while Hybrid mode already keeps static
UI/text lossless via `speshka` and applies GPU SharpYUV to `4:2:0` video.

### Stacked alpha-below-picture hardware video (`NV12` double-height alpha)

Idea: Pack ARGB alpha into a second `NV12` luma half below the picture and
reconstruct premultiplied RGBA in a decode shader.

Not tried because stacking alpha doubles vertical encode resolution, halves
maximum hardware video resolution, adds wire complexity, and destroys zero-copy
`NV12` `wl_subsurface` DMA-BUF host scanout in
`crates/wprsc/src/client/hw_video.rs`.
`crates/wprsd/src/server/vulkan/pipeline.rs` already partitions opaque video
sub-rects inside ARGB windows alongside lossless `speshka` outside overlays.

### SVT-AV1 managed LTR frames and QUIC/WebTransport video FEC

Idea: Use SVT-AV1 long-term reference (LTR) frames or Reed-Solomon / RaptorQ
forward error correction over QUIC/WebTransport datagrams for video loss
recovery.

Not tried because `wprs` delivers Wayland and video frames over reliable
in-order streams (Unix sockets, TCP, QUIC/WebTransport bidi streams) rather than
lossy RTP datagrams, so loss-recovery LTR state machines or video-frame FEC
would add complexity and overhead without a lossy transport channel to recover
from.

### Switching QUIC congestion control to `Bbr3Config`

Idea: Replace `noq-proto`'s default `CubicConfig` in
`crates/wprs-protocol/src/quic.rs` with `Bbr3Config`.

Not tried on `iroh 1.6.0` / `noq-proto 1.6.0` because `noq-proto 1.6.0`'s `Bbr3`
hardcodes `SpaceKind::Data` across all three packet spaces (breaking
`binary_search_by_key`), updates the model before `on_end_acks` RTT and loss
detection, and reports un-decayed peak `max_bw` while app-limited, and `iroh
1.6.0` does not re-export `Bbr3Config`.

### Dropping `bitdepth_16` feature on `glycin-ng-rav1d`

Idea: Disable `bitdepth_16` on `glycin-ng-rav1d` in `Cargo.toml` to shrink
binary size since `crates/wprsc/src/video/rav1d_dec.rs` only decodes 8-bit video
frames.

Not tried because disabling `bitdepth_16` on `glycin-ng-rav1d` breaks upstream
assembly symbol linking.
