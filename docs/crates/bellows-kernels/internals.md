---
title: Internals
parent: bellows-kernels
grand_parent: Crates
nav_order: 6
---

Design notes that matter to callers: how the SPIR-V is produced, how push constants and grids are laid out, how the matmul and attention kernels are chosen, and what the launchers validate. One entry per shader is on [Shaders](shaders.md); byte layouts on [Weight formats](weight-formats.md).

## SPIR-V build

* Sources: `crates/bellows-kernels/glsl/`. 38 entry files `*.comp` (one per pipeline family) and 8 includes: `common.glsl` (bf16, fp8 and KV-word helpers), `weights.glsl` (the weight-format abstraction), `matvec.glsl`, `matmul_coop.glsl`, `moe_matvec.glsl`, `paged_attention.glsl`, `flash_attention.glsl`, `qkv_rope_store.glsl`. Variants are thin `.comp` files that `#define` a format (`W_BF16`, `W_FP8`, `W_INT4`, `W_GGUF`, `KV_FP8`) and include a body.
* `scripts/shaders.sh` compiles every `glsl/*.comp` into `crates/bellows-kernels/spv/<name>.spv`:

  ```bash
  glslc --target-env=vulkan1.2 -O -I "$dir/glsl" -o "$dir/spv/$name.spv" "$src"
  spirv-val --target-env vulkan1.2 "$dir/spv/$name.spv"
  ```

  It needs `glslc` (shaderc) and `spirv-val` (SPIRV-Tools), runs with `set -euo pipefail`, and prints `spv/<name>.spv` per file. Run it after editing any GLSL file.
* The `.spv` files are committed. `src/lib.rs` embeds each with `include_bytes!("../spv/<name>.spv")` and lists all of them in [`SPIRV`](api.md#spirv). Building the crate therefore needs no shader toolchain.
* The test `spv_matches_sources` (in `tests/kernels.rs`) recompiles every entry of `SPIRV` with the same `glslc` flags into a temporary directory and fails with `spv/<name>.spv is stale: run scripts/shaders.sh` when the bytes differ. It is skipped when `glslc` cannot be started. It does not run `spirv-val`. Byte equality also depends on the installed shaderc version.
* Required device features follow from the extensions the shaders use: subgroup basic/arithmetic/clustered/shuffle (all kernels with reductions), `GL_KHR_cooperative_matrix` and f16 arithmetic (GEMM and prefill attention only, built only when available), `GL_KHR_memory_scope_semantics`.

## Pipelines

`Context::kernel(name, spirv, bindings, push_size, spec)` creates one compute pipeline: storage buffers at bindings `0..bindings` of set 0, `push_size` bytes of push constants, specialization constants `0..spec.len()`. `Recorder::dispatch` checks that the buffer count and push size match, that each group count is between 1 and the device limit, the slice offset alignment and the storage-buffer range; then binds the slices as storage buffers and records the dispatch, followed by a full memory barrier.

The names given to pipelines appear in `bellows-vk`'s GPU profile (`Context::take_profile`): `matvec_bf16x4`, `matmul_coop_fp8_block`, `matmul_coop_gguf12_2`, `moe_matvec_int4x8`, `paged_attention_fp8_k2`, `flash_attention_d128`, `flash_attention_bidi_d64`, ...

Push constants are packed little-endian, 4 bytes per field, in the order of the shader's `push_constant` block (private `Push` builder).

### Grids larger than the device limit

Kernels whose block count can exceed the x limit (matmul column blocks, norm rows, activations) spread it: `spread(ctx, blocks)` returns `[blocks, 1]` if `blocks <= min(max_workgroup_count[0], 65535)`, else `[max_x, ceil(blocks / max_x)]`; the shader computes `block = WorkGroupID.x + WorkGroupID.y * NumWorkGroups.x` and exits past the end. Kernels that put rows (or heads) in y or z do not spread: more rows than the device's y/z limit are refused by `Recorder::dispatch`.

## The weight-format abstraction

`weights.glsl` lets one kernel body (matvec, GEMM, MoE matvec) run on every weight format. The including file defines one of `W_BF16`, `W_FP8`, `W_INT4`, `W_GGUF` and gets:

* the weight buffer at binding 1 (`uvec4 w[]` for bf16, `uvec2` for fp8, `uint` for int4 and GGUF), the scales or tables at binding 3, `y` at binding 2, `bias` at binding 4;
* the shared push-constant block `m, n, k, accumulate, bn, bk, kblocks, has_bias, ystride` (36 bytes; the MoE kernels add `cap, xdiv, experts`, 48 bytes);
* `W_RAW wload(n, j)`: the raw load of the 8 weights `k = 8j .. 8j + 7` of row `n` (one `uvec4` of bf16, one `uvec2` of fp8, one `uint` of int4; for GGUF the 4 words `gguf_load` needs);
* `wdecode(raw, n, j, out lo, out hi)`: the 8 weights as two `vec4`s, scaled;
* for fp8 only, `fp8_late_scale()`: whether the scale is constant along `k` (`bk >= k` and `bn == 1` or `bn >= n`), and `fp8_column_scale(n)` = 256 x the scale of output `n`. The matvec then takes `fp8x4_raw` (no scale, no 2^8) and scales each output once, and the f16 GEMM stages the e4m3 bits moved into f16 bits (`fp8x4_half` in `common.glsl`, exact: the value x 2^-8) and scales in the epilogue. Scaling every weight, with two integer divisions per 8 weights to find its scale, held the GEMM to about a third of the bandwidth at decode batch sizes. 128 x 128 block scales keep `wdecode`;
* `W_ZERO`, and `y_out(yi, n, v)`: adds `bias[n]` when `has_bias`, then `y[yi]` when `accumulate`.

Loads and decodes are split so the matvec can issue several independent loads before it decodes any (latency hiding). Output rows are `ystride` floats apart, which is what `matmul_strided` sets; the other launchers pass `ystride = n`. The per-format decoding is on [Weight formats](weight-formats.md).

## Matmul kernel selection

`matmul`, `matmul_strided` and `matmul_with(MatmulKind::Auto, ...)` resolve the kernel as follows:

0. FP8 weight with a scale constant along `k`, `m >= 3`, float8 builds present (`has_fp8_act()`), scratch set and large enough, `n % 16 == 0`, a float8 build whose slice divides `k` -> **`quant_fp8` + float8 GEMM** (below).
1. `k % 8 != 0` -> **Basic** (`matmul_bf16.comp`; bf16, no bias, `ystride == n` only).
2. `m <= 8` (FP8 weights: `m <= 2`) -> **Matvec**, the build for `NR` = the smallest of 1-6 and 8 that is `>= m`.
3. `has_coop()` and `k % 32 == 0` -> **Coop**, the first GEMM build that fits (below).
4. otherwise **Matvec** with `NR = 8`, `ceil(m / 8)` row blocks in z.

`MatmulKind::Matvec` with `m > 8` also uses `NR = 8`. Every weight is read once per row block, so the matvec reads the weight `ceil(m / 8)` times; the GEMM reads it `ceil(m / BM)` times and computes in f16.

### GEMM builds (`CoopShape`)

`Kernels::new` builds the GEMM three times per format; `prepare_gguf` does the same per GGUF type. The private `CoopShape` sets five specialization constants `WM, WN, SGM, SGN, BK` (a sixth, the ggml type, for GGUF). With `subgroups = clamp(256 / subgroup_size, 2, 16)` (4 for 64-lane subgroups, 8 for 32-lane):

| Build | WM x WN accumulators per subgroup | SGM x SGN subgroups | BK | Tile BM x BN | Chosen for |
|---|---|---|---|---|---|
| Strip | 1 x 1 | 1 x subgroups | 128 | 16 x 16·subgroups | `m <= 16` and `k % 128 == 0` |
| Stack | 1 x 2 | subgroups x 1 | 128 | 16·subgroups x 32 | `m <= 16·subgroups` and `k % 128 == 0` |
| Block | 4 x max(8 / (subgroups / 2), 1) | 2 x subgroups / 2 | 32 | 128 x 128 | any `m` (`k % 32 == 0`) |

The first row whose condition holds is used. The source comment, from measurements on RDNA3 with `examples/matmul_bench.rs`: the narrow builds keep enough workgroups in flight to stream the weight at near full bandwidth for few rows; the block build reuses fragments for compute-bound prefill. Each GEMM workgroup has 256 threads; x is converted to f16 and the weight decoded to f16 into shared memory `BK` columns at a time, with the next slice fetched into registers during the multiply. Grid: `spread(ceil(m / BM) * ceil(n / BN))` in x/y, z = 1.

**Tile order.** The tiles are numbered in groups of `GROUP = 8` row tiles; within a group the row tiles vary fastest. The workgroups in flight together then share their weight tiles and activation rows, and each weight is read from memory about once. The earlier order (column tiles fastest, row tiles in z) re-read the whole weight for every 128 rows once the weight outgrew the cache. On the R9700, bf16, m = 1024: lm_head 151936 x 2048 12.05 -> 5.48 ms, gate_up 24576 x 4096 3.58 -> 2.12 ms; the long-K down 4096 x 12288 went 1.09 -> 1.19 ms, the one shape that lost. Double-buffering the shared tiles (one barrier per slice) was tried and was slower: doubling shared memory cost more occupancy than the barrier saved.

### Float8 builds

With `has_fp8_act()`, `matmul_coop_f8` is built twice (spec `WM, WN, SGM, SGN, BK, GROUP`, `GROUP` = `FP8_ACT_GROUP` = 8), measured on an R9700 (wave64, 4 subgroups) with `examples/coop_sweep.rs`:

| Build | WM x WN | SGM x SGN | BK (bytes) | Tile | Chosen for |
|---|---|---|---|---|---|
| `matmul_coop_f8_stack` | 1 x 1 | subgroups x 1 | 256 | 16·subgroups x 16 | `m <= 16·subgroups` and `k % 256 == 0` |
| `matmul_coop_f8_block` | 4 x 4 | 2 x subgroups / 2 | 128 | 128 x 128 | any `m`, `k % 128 == 0` |

The tile order is grouped as above (group sizes 1 to 64 measured; 8 and 16 were best). `Auto` quantizes `x` into the scratch with `quant_fp8` before each such matmul; inputs shared by several matmuls are quantized again each time (6 to 80 us, a few percent of the GEMM).

## Paged attention: splits and builds

`paged_attention` (`paged_attention.glsl`) gives each workgroup one listed row, one KV head and up to 8 (`ATTENTION_GROUP`) of the query heads sharing it, so `workgroups = hkv * ceil((hq / hkv) / 8) * listed`. Then:

* **Splits (flash decoding)**. `splits = clamp(min(ceil(256 / workgroups), ceil(max_keys / 32)), 1, 256)`; with a `scratch` slice it is further limited to `scratch.len() / (listed * hq * (dim + 2) * 4)` (at least 1); without scratch it is 1. With `splits > 1`, `chunk = ceil(max_keys / splits)` keys per split, the partial results go to `scratch` as f32 `[listed, hq, splits, dim + 2]` = (max, sum, acc[dim]) in base 2, and `attention_combine` merges them into `out` (a split beyond a row's keys has sum 0). With `splits == 1`, `chunk = u32::MAX` and results go straight to `out`.
* **Keys per subgroup step (`KPI`)**. `words = dim * kv.bytes() / 4` u32 words per KV row. When `8 <= words < subgroup_size` and `subgroup_size % words == 0`, `KPI = subgroup_size / words`: the `_k2` build for 2, `_k4` for 4; any other case uses the `KPI = 1` build (extra lanes idle). With `KPI > 1`, lane groups of `words` lanes each take a key and reduce with clustered adds.
* Push constants (40 bytes): `rows, hq, hkv, dim, block_size, max_blocks, scale, splits, chunk, mapped`. Grid `[hkv * ceil(group / 8), listed, splits]`, 128 threads. Combine: push (20 bytes) `rows, hq, dim, splits, mapped`, grid `[hq, listed, 1]`, 128 threads.
* Without a row map, the `info` slice is bound in the row-map slot (unused); without splits, `out` is bound in the scratch slot.
* Softmax runs in base 2: `q` is pre-multiplied by `scale * log2(e)` (and by 256 for fp8 caches, whose K values are unpacked without their 2^8 factor).

### Prefill attention builds

`Flash::new` builds `flash_attention` (f16 KV, causal and bidirectional) and `flash_attention_fp8` (causal only) for head sizes 64, 128 and 256, with specialization constants `[D, NSG, CAUSAL]`, `NSG = max(256 / subgroup_size, 1)` subgroups of 16 query rows each (block of `16 * NSG` rows). Nothing is built unless the device has `float16`, cooperative matrices with f16 16x16x16 and `subgroup_size >= 16` (each subgroup uses 4 lanes per row in shuffles). A head size is skipped when the shared memory, computed as

```text
ld2 = dim / 2 + 4;  bq = NSG * 16
kv  = max(bq * ld2, 2 * 32 * ld2) * 4
bytes = kv + NSG * (16 * 32 * 4 + 16 * 40 * 2 + 16 * 16 * 4 + 2 * 16 * 4)
```

exceeds `DeviceInfo::max_shared_memory`. Keys are processed in tiles of 32 (`BKV`).

## What the launchers check

The launchers check what is cheap and catches common mistakes; the GPU does not bounds-check further (behaviour on an out-of-range index depends on the driver's robust buffer access). Specifically:

* Element counts of the main inputs and outputs are checked (`fits`: `<kernel>: <name> has B bytes, needs N`), and shape rules (`need`). Errors are `Error::Usage` and nothing is recorded.
* KV pools are checked to be equal and whole blocks (`paged_attention`, `flash_attention*`, `qkv_rope_store*`), `kv_store`'s pool whole rows, and the embedding table whole rows.
* Buffers indexed by GPU data must be whole units (`<kernel>: <name> has B bytes, not whole units of U`): the rope table (rows of `dim`, or `rot` in `qkv_rope_store*`), block `tables` (rows of `max_blocks`), `gather_rows`'s `x` (rows of `width`), the conv state (slots of `(K - 1) x channels`), the delta state (slots of `nv x 128 x 128`). The small buffers are size-checked: `conv1d`'s `positions`, `conv_state`'s `x` and stride, `gated_delta`'s `conv`/`proj`/`a_log`/`dt_bias`/`norm_w`/`out` (one row or head each), `moe_combine`'s `weights`, `moe_matmul`'s `lists`/`counts` and `0 < top_k <= experts`, `cap >= rows`.
* Not checked: index **values** (`ids`, `slots`, `idx`, positions against the rope table, block ids, state slots, rowmap entries, sequence numbers against the tables), as they live in GPU memory. The callers (bellows-model) build them from their own bookkeeping.
* Zero sizes that used to panic are errors or harmless: `paged_attention`/`flash_attention*` with `hq == 0` (bad shape), `moe_matmul` with `Fp8 { bn: 0 | bk: 0 }` or `Int4 { group: 0 }` (bad format), `attention_plan` with `Some(0)` (maps every row), `flash_attention_bidirectional` with a key count of 0 (zero output; the shader loops `kb < last + 1`).
* Zero counts: `Recorder::dispatch` refuses a zero group count, so most launchers fail with `<pipeline>: [x, y, z] workgroups` when `rows`, `n` or a size is 0. `matmul*` refuse `m == 0` themselves; `paged_attention` with nothing listed and `flash_attention*` with `n == 0` return `Ok(())`.
* Subgroup size: `Kernels::new` refuses devices whose subgroups are not 32 or 64 lanes (`<device>: subgroups of N lanes are not supported (bellows' kernels need 32 or 64)`). `paged_attention.glsl` keeps at most 4 (`MAXE`) words per lane and 4 (`MAXSG`) subgroups per 128-thread workgroup, and the GEMM computes its subgroup count as `clamp(256 / subgroup_size, 2, 16)`: both hold for 32 and 64 lanes only. lorien's Radeon 7900 XTX (RADV) passes. *Unverified:* other vendors (NVIDIA GPUs report 32 lanes; Intel GPUs often report 16 or fewer and would be refused).
