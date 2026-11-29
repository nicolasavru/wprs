# Rejected and Unattempted Optimizations

This ledger records plausible performance, compression, and memory
optimizations that were either benchmarked and rejected or intentionally skipped
due to a low expected ceiling or unfavorable complexity tradeoff. Update it
whenever a future optimization is evaluated and turned down so later work does
not repeat the same dead ends.

All empirical codec and pipeline measurements below were run on `release-lto`
builds (`-C target-cpu=x86-64-v3`, alignment-controlled with
`-align-all-functions=6`, both 16C/8D multithreaded and 1T `tcache=0`) across
real desktop screenshots, incremental UI/scroll/tab-switch sequences, and
synthetic stress workloads.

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
of the sweep-line validator in `src/filtering/mod.rs`.

Rejected because despite a `13.5x`–`18.3x` isolated microbenchmark speedup,
per-frame savings were only `0.13 us/frame` (typing), `1.0`–`1.5 us/frame`
(scroll/popup), `5.7`–`7.2 us/frame` (full 4K / web), and `39.9 us/frame`
(540-tile split), disappearing under `-align-all-functions=6` alignment control
(`-0.9%` to `+0.1%`). Not worth `+192/-8` production lines on the `unsafe`-write
soundness boundary.

### Full cross-frame scratch reuse in `ShardingCompressor`/`Decompressor`

Evaluated hoisting all per-frame scan/plan vectors onto `ShardingCompressor` and
`ShardingDecompressor`, switching `tile_rects` to `Arc<[TileRect]>`, and
stack-allocating `DecodeCacheCtx::put_claimed` with 64 B alignment padding.

Rejected because driving per-frame scratch allocations down to `0 ops / 0 B` on
static/typing frames moved alignment-controlled E2E latency by `0`–`7 us/frame`
(`< 1%`) while embedding `DecodeScratch` inline caused repeatable MT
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

## Intentionally Not Tried (Low Expected Ceiling / Unfavorable Tradeoff)

### Fusing `decode_palette_tile` bounds validation into LUT expansion

Idea: Remove the upfront `validate_palette_indices` pass on `< 256`-color
palettes and check index bounds inline during LUT expansion.

Not tried because `256`-color palettes already skip validation completely
(`src/filtering/palette.rs`). For `< 256` colors, the upfront SIMD validator
scans `<= 64 KiB` of L2-hot bytes immediately after Zstd decompression (`< 1%`
decode ceiling), while fusing bounds checks into LUT expansion either dirties
live `wl_shm` or cache-slot memory before rejecting corrupt wire data or
duplicates checked/unchecked SIMD decode kernels across five backends.

### Decode-side `CacheHit` CCX/L3 work-stealing affinity on `wprsc`

Idea: Partition `blit_hits_worker_with` blits deterministically by `tile.y` or
`slot_id` across decode workers with cache-line-aligned work-stealing buckets
(mirroring encode-side Phase A->B affinity).

Not tried because unlike encode Phase A->B (where the same core writes a tile to
L2 and re-reads it microseconds later), `CacheHit` blits occur frames or seconds
later after intervening work has churned private caches; `tab_4k_aba_return`
decode is already `~0.88 ms/frame` total, and transitioning `ClientTileCache` to
compressed S3-FIFO L2 + optional raw L1 changes the decode cache layout anyway.

### Receive-side zero-copy `rkyv::access` on `Object` and `DataToTransfer`

Idea: Replace `rkyv::from_bytes` deserialization with zero-copy `rkyv::access`
views across Wayland request/event handlers to eliminate receive-side clones.

Not tried because small Wayland `Request`/`Event` messages are tiny and off the
pixel hot path (`_int_malloc`+`_int_free` are `~0.25%` of total CPU), while
`Archived<T>` types would leak across handler signatures. Large clipboard
`DataToTransfer` payloads are better handled via `<= 64 KiB` chunked streaming
in the prioritized `write_loop` (reusing a persistent `AlignedVec` on the send
side via `rkyv::api::high::to_bytes_in` is tracked separately).
