---
title: Shaders
parent: bellows-kernels
grand_parent: Crates
nav_order: 7
---

One entry per `glsl/*.comp` (36), grouped by family, with the include files they share. "Bindings" are storage buffers of set 0 in binding order; "push" lists the push-constant fields in order (all 4 bytes); "spec" lists specialization constants by id. "Grid" is the dispatch the launcher records. Types: f32 unless stated; u32 for ids and indices.

## Shared includes

| File | Content |
|---|---|
| `common.glsl` | `bf16_lo`/`bf16_hi` (bf16 pair from a u32, element `2i` low); `fp8x4_half` (four e4m3 bytes moved into f16 bits, two `packHalf2x16` words, the values x 2^-8, no conversion); `fp8x4_raw`/`fp8x4` (four e4m3 bytes to floats exactly, via f16 bit placement; `_raw` omits the 2^8 factor); `fp8_byte`/`pack_fp8x4` (f32 to e4m3, clamped to +-448, round to nearest even through f16); the KV-word macros: `KV_N` (2 for f16, 4 with `KV_FP8`), `KVEC`, `kv_unpack`, `kv_unpack_raw`, `KV_RAW_SCALE` (1 or 256), `KV_GATHER`, `KV_SCATTER` |
| `weights.glsl` | the weight-format abstraction (see [Internals](internals.md#the-weight-format-abstraction) and [Weight formats](weight-formats.md)); for fp8 also `fp8_late_scale()` and `fp8_column_scale(n)`, used by the matvec and the f16 GEMM when the scale is constant along `k` |
| `matvec.glsl`, `matmul_coop.glsl`, `moe_matvec.glsl` | matmul bodies, included after a `W_*` define |
| `paged_attention.glsl`, `flash_attention.glsl`, `qkv_rope_store.glsl` | attention bodies, included with or without `KV_FP8` |

## Matmul

### `matvec_bf16`, `matvec_fp8`, `matvec_int4`, `matvec_gguf` (body `matvec.glsl`)

`y[m, n] (+)= sum_k x[m, k] * W[n, k] (+ bias[n])` for few rows. Every weight is read once for all `NR` rows of the workgroup.

* Bindings: 0 `x` (as `vec4`), 1 `W`, 2 `y`, 3 scales / GGUF tables (bf16: the weight slice again, unused), 4 `bias` (or `y`, unused).
* Push: `m, n, k, accumulate, bn, bk, kblocks, has_bias, ystride`.
* Spec: 0 `NR` (rows per workgroup: 1-6, 8); GGUF: 1 `GGML_TYPE` (default 8); 2 `CPT` (output columns per thread group, default 1).
* Workgroup 64 x 4: 4 thread groups (`COLS`) of 64 threads, each owning `CPT` neighbouring output columns; per step a thread loads 8 weights of each of its columns, decodes them, then loads its 8 values of each row of x once and uses them for all `CPT` columns. `UNROLL` = (4, 2, 1 for `NR` < 4, < 8, = 8) / `CPT` (at least 1) steps of loads in flight. Partial sums reduce with `subgroupAdd`, then across the subgroups of a group in shared memory (`part[COLS * CPT][8][NR]`). Rows past `m` re-read the last row and columns past `n` the last column; neither is written.
* `CPT` = 4 for GGUF builds of 2 rows or more, else 1 (`matvec_cpt`): x (32 bytes per row for 8 weights) outweighs GGUF weights (2-9 bytes per 8), so sharing its loads lets a few rows cost about what one does; one row is fastest with `CPT` 1, and bf16 weights gain nothing.
* GGUF builds (`GGUF_SHARED_TABLES`): the workgroup first copies its type's lookup table (IQ2_XXS grid, IQ3_XXS grid or IQ4 levels) from binding 3 into shared memory (`stab`, read through `gtab_at`). Q8_0, Q6_K, IQ4_XS and IQ2_XXS decode unscaled (`gguf_decode` / `wdecode_s` give the 8 weights and their scale apart), and the scale multiplies the 8-weight dot product once. IQ3_XXS keeps the per-weight scaled decode on this path: the unscaled form and the XOR sign trick were about 10% slower at 3 rows and more.
* IQ3_XXS with 1 or 2 rows takes a separate loop: each thread decodes a whole 32-weight sub-block (its scale and sign words loaded once) instead of 8 weights, with 1-4 sub-blocks in flight. On the 27B's shapes, 1 row went from 100-117 us to 83-93 us. With 3 rows or more its strided x loads made it slower, so those builds keep the 8-weight loop (they usually take `matvec_gguf_q8`, below).
* Grid: x·y = `ceil(n / (4 * CPT))` column blocks (spread), z = `ceil(m / NR)`.
* Requires `k % 8 == 0`.

### `quant_q8` and `matvec_gguf_q8` (int8 activations for IQ3_XXS)

What `matmul` runs instead of `matvec_gguf` for IQ3_XXS weights when the device has accelerated packed int8 dot products (`DeviceInfo::integer_dot`; see [`gguf_int8_activations`](api-matmul.md#kernelsgguf_int8_activations)). It is llama.cpp's MMVQ approach: x goes to int8 first, then the products run on `v_dot4_i32_i8` (4 multiply-adds per instruction) instead of f32 FMAs.

`quant_q8`: x f32 `[m, k]` in blocks of 32 (one thread each) to `q` (4 int8 per word, `k = 4i + b` at bits `8b`) and `d [m, k / 32]` f32, with `d = max |x| / 127` and each value `roundEven(x / d)` clamped to ±127 (all zero for an all-zero block). Bindings 0 `x`, 1 `q` (`uvec4`), 2 `d`; push `rows, k`; workgroup 64; grid `ceil(m * k / 32 / 64)`. `k % 32 == 0`.

`matvec_gguf_q8`: `y (+)= sum over blocks of d_x * d_w * (int8 x . int8 w)`. The same layout as `matvec_gguf` (4 thread groups of 64, `CPT` columns each, spec 0 `NR`, 1 `GGML_TYPE` (18), 2 `CPT`), but each thread takes whole 32-weight sub-blocks, which line up with x's blocks. Per sub-block a thread decodes its 32 grid bytes into 8 words of signed int8: the 4 sign bits of a word make a byte mask `m`, and `(g ^ (m * 0xff)) + m` negates those bytes (grid values are never 0, so the `+ 1` cannot carry into the next byte). Then for each row, 8 `dotPacked4x8EXT` against x's 8 words give one integer sum, multiplied once by `d_x * d_w`. Bindings 0 `q` (`uvec4`), 1 `W`, 2 `y`, 3 tables, 4 `bias`, 5 `d`; push as the matvec.

Cost on lorien (7900 XTX), 27B shapes (`gguf_matvec_bench 18`, quantization included): 34816 x 5120 at 1/3/5/8 rows 94-102/99/102/126 us (f32 path 94/156/184/244); 5120 x 17408 at 1 and 5 rows 66 and 63 us (89 and 107). x is 4 times smaller and the dot product 4 times cheaper, so extra rows cost little.

### `matmul_coop`, `matmul_coop_fp8`, `matmul_coop_int4`, `matmul_coop_gguf` (body `matmul_coop.glsl`)

The same product with `VK_KHR_cooperative_matrix`: f16 inputs, f32 accumulation, 16x16 fragments.

* Bindings and push as the matvec.
* Spec: 0 `WM`, 1 `WN`, 2 `SGM`, 3 `SGN`, 4 `BK`; GGUF: 5 `GGML_TYPE`. Tile `BM = SGM·WM·16` by `BN = SGN·WN·16`; see [GEMM builds](internals.md#gemm-builds-coopshape).
* Workgroup 256 threads. Shared memory: x slice `[BM][BK]` and W slice `[BN][BK]` as `f16vec4` with a row pitch of `BK / 4 + 2` (padding against bank conflicts), plus one 16x16 f32 staging tile per subgroup for edge tiles. The next K slice is loaded into registers while the current one is multiplied.
* Output: whole 16x16 tiles are stored directly (bias added by loading a stride-0 row tile, old `y` by loading the tile when accumulating); edge tiles go through shared memory and `y_out` per element.
* FP8 with a scale constant along `k` (`fp8_late_scale()`): the e4m3 bits are staged as f16 bits (`fp8x4_half`) without scaling, and the epilogue multiplies each output column by `fp8_column_scale` (stride-0 load of the scales for per-channel weights).
* Grid: x·y = `ceil(m / BM) * ceil(n / BN)` (spread), z = 1; tiles numbered in groups of 8 row tiles, row tiles fastest within a group (see [GEMM builds](internals.md#gemm-builds-coopshape)). Requires `k % BK == 0`.

### `quant_fp8` and `matmul_coop_f8`

The float8 path for FP8 weights on devices with e4m3 cooperative matrices (`GL_EXT_float_e4m3`, `VK_EXT_shader_float8`; RDNA4).

`quant_fp8`: dynamic per-row quantization of the activations, what vLLM does for "FP8-dynamic" checkpoints. Row `r` of `x [m, k]` becomes `q[r] = e4m3(x[r] / s[r])`, `s[r] = max |x[r]| / 448` (1 for an all-zero row). Rows `m` up to the grid size (the padding to the GEMM's tile height) get zero bytes and `s = 0`.

* Bindings: 0 `x` (as `vec4`), 1 `q` (bytes read as `uint`), 2 `scales`. Push: `m, k` (8 bytes). Workgroup 256 (max by `subgroupMax` and shared memory). Grid `[fp8_act_rows(m), 1, 1]`. `k % 4 == 0` (the launcher asks `k % 16 == 0`).

`matmul_coop_f8`: `y[m, n] (+)= sx[m] * sw[n] * sum_k q[m, k] * W[n, k] (+ bias[n])`, both operands e4m3, f32 accumulation. The weights reach the matrix unit as stored: no decode, no conversion.

* Bindings: 0 `q`, 1 `W` (both `uvec4`), 2 `y`, 3 `wscale`, 4 `bias` (or `y`), 5 `xscale`. Push: the matmul block (`m, n, k, accumulate, bn, bk, kblocks, has_bias, ystride`).
* Spec: 0 `WM`, 1 `WN`, 2 `SGM`, 3 `SGN`, 4 `BK` (bytes), 5 `GROUP` (row tiles per group of the tile order, 8). See [Float8 builds](internals.md#float8-builds).
* Workgroup 256 threads. Shared memory: the q and W slices as `uvec4` arrays with a row pitch of `BK / 16 + 1`, read as e4m3 matrices (`coopMatLoad` offsets and strides count `uvec4`); a quarter of the f16 GEMM's footprint for the same tile. The next slice is fetched into registers while the current one is multiplied. Weight rows past `n` re-read row `n - 1` (never stored); q rows are padded by `quant_fp8`.
* Epilogue: row scales by a stride-0 column-major load of `xscale`, channel scales by a stride-0 row-major load of `wscale` (or the one per-tensor scale), then bias and the old `y`; edge rows through shared memory.
* Grid: x·y = `ceil(m / BM) * ceil(n / BN)`, grouped tile order. Requires `n % 16 == 0`, `k % BK == 0`, per-channel (`bn = 1`) or per-tensor (`bn >= n`) scales constant along `k`.

### `matmul_bf16`

The first, simple kernel (`MatmulKind::Basic`): bf16 weights only, no bias, no stride.

* Bindings: 0 `x` (f32), 1 `W` (bf16 pairs), 2 `y`. Push: `m, n, k, accumulate` (16 bytes).
* Workgroup 64 x 4: 4 columns x `TM = 8` rows; each thread walks bf16 pairs along k; shared-memory tree reduction.
* Grid: x·y = `ceil(n / 4)`, z = `ceil(m / 8)`. Requires even `k`.

## Mixture of experts

### `moe_route`

Routing, one workgroup (64 threads) per token row: the row's logits go to shared memory (strided loads), the max and the sum of `exp(logit - max)` are parallel reductions, then `k` rounds each take the arg-max over the experts not yet taken (larger logit wins, ties to the lower index; a 1024-bit `taken` mask in shared memory) with a parallel reduction; weights `exp(logit - max) / sum`, renormalised by their sum when `renorm`. Appends `row * k + slot` to `lists[expert * cap + atomicAdd(counts[expert], 1)]`. It replaced a thread per row looping over all experts `k + 2` times with dependent loads, which took about 230 us per layer in a Qwen3.5-35B-A3B decode step (256 experts, one token), half of the step; the profile charged it to the neighbouring commands. Batch-1 decode on the R9700 went from 52 to about 105 tok/s.

* Bindings: 0 `logits`, 1 `weights [rows, k]`, 2 `lists [E, cap]`, 3 `counts` (the first `E` words are zeroed by the launcher with `zero_u32`; the words behind them are `moe_tiles`' table).
* Push: `rows, experts, k, cap, renorm` (20 bytes). Workgroup 64. Grid `[rows, 1, 1]`.
* Limits: 1024 experts (`lg[1024]`, `taken[32]`), top 16 (`chosen[16]`, `wsel[16]`).

### `zero_u32`

`x[i] = 0` for `i < n`. The launcher clears `counts` with it before `moe_route` (instead of `vkCmdFillBuffer`: a transfer command between compute dispatches). Binding 0 `x`, push `n` (4 bytes), workgroup 256, grid `[ceil(n / 256), 1, 1]`.

### `moe_tiles`

The tile table of the MoE matvec, built after `moe_route` in one workgroup of 256 threads: each thread sums `ceil(counts[e] / nr)` over a run of experts, an inclusive prefix sum over the threads gives each run's first tile, and each thread writes its experts' tiles to `c[experts + tile] = expert << 20 | first pair index in the list`; slots from the tile count up to `bound` get `0xffffffff`. Binding 0 `c` (the `counts` buffer: `E` counts, then the table), push `experts, nr, bound` (12 bytes), grid `[1, 1, 1]`.

### `moe_matvec_bf16`, `moe_matvec_fp8`, `moe_matvec_int4`, `moe_matvec_gguf` (body `moe_matvec.glsl`)

The experts' matmuls: weights of all experts stacked as `[E * N, K]`; expert `e` processes the pair ids `lists[e * cap ..][.. counts[e]]`; `y[pair, :] (+)= W_e . x[pair / xdiv, :]`. As `matvec.glsl` otherwise (4 columns of 64 threads, `NR` pairs per workgroup sharing each weight load). No bias.

* Bindings: 0 `x`, 1 `W`, 2 `y`, 3 scales / tables, 4 (unused; the launcher binds `y`), 5 `lists`, 6 `counts`.
* Push: the 9 matmul fields plus `cap, xdiv, experts` (48 bytes). Spec: 0 `NR` (1, 2, 4 or 8); GGUF: 1 `GGML_TYPE`.
* Grid: x = `ceil(N / 4)`; tile `t = y + z * (grid y)`. A tile is an expert's next `NR` pairs, the experts in order: each workgroup reads its tile (expert and first pair) from the table `moe_tiles` built in `counts` behind the `E` counts (a first version found it in every workgroup with a 256-thread prefix sum over `counts`: 605 us against 535 us per call at 32 rows once the table replaced it), and tiles past the last exit (`0xffffffff`). The launcher sizes the grid to an upper bound of the tile count, not `E` times the row count: in a decode batch most experts have no pairs, and the old grid `[ceil(N / 4), E, ceil(rows / NR)]` launched mostly empty workgroups (Qwen3.5-35B-A3B, 256 experts, 32 rows: 97% empty; 3.5 ms per layer before, 1.16 ms after on lorien). Output row index is `pair * n` (no stride).

### `moe_coop_bf16`, `moe_coop_fp8`, `moe_coop_int4`, `moe_coop_gguf` (body `matmul_coop.glsl` with `MOE`)

The experts' matmuls on the matrix units (prefill and batched decode; the launcher picks it from 6 pairs per expert). The cooperative-matrix GEMM with three changes under `MOE`: grid z is the expert `e`; the x grid covers `ceil(cap / BM)` row tiles times the column tiles and tiles past `ceil(counts[e] / BM)` row tiles exit (row tiles vary fastest, so workgroups in flight share the expert's weight tiles); each workgroup first copies its rows' pair ids from `lists` to shared memory (`pair_of[BM]`, the last pair repeated past the count), gathers x row `pair / xdiv` for each, reads weight row `e * N + n`, and scatters every output tile through the shared staging tile to `y[pair * N + n]` (no direct `coopMatStore`, as the rows are not contiguous). FP8 weights always decode in `stage` (no late scale: the column scales would be the expert's). No bias.

* Bindings: as `moe_matvec` (0 `x`, 1 `W`, 2 `y`, 3 scales / tables, 4 unused, 5 `lists`, 6 `counts`).
* Push: the 9 matmul fields plus `cap, xdiv, experts` (48 bytes; `experts` unused). Spec: the five layout constants (built in the block shape only: 128 x 128 tiles, `BK` 32); GGUF: 5 `GGML_TYPE`.

### `moe_combine`

`h[r, i] += sum_s weights[r, s] * y[r * K + s, i]`. Bindings: 0 `h` (in/out), 1 `y`, 2 `weights`. Push: `rows, dim, k`. Workgroup 256. Grid `[ceil(dim / 256), rows, 1]`.

## Attention

### `paged_attention`, `paged_attention_fp8` (body `paged_attention.glsl`)

Causal GQA attention over a paged KV cache for a batch that mixes prefill chunks and decodes. Row `r` belongs to sequence `info[2r]` at position `info[2r + 1]` and attends keys `0 ..= position` through the block table.

* Bindings: 0 `q`, 1 `kpool`, 2 `vpool`, 3 `o`, 4 `info`, 5 `tables`, 6 `part` (split scratch), 7 `rowmap`.
* Push: `rows, hq, hkv, dim, block_size, max_blocks, scale, splits, chunk, mapped` (40 bytes). Spec: 0 `KPI` (keys per subgroup step: 1, 2, 4).
* Workgroup 128 threads; one listed row x one KV head x up to `MAXG = 8` query heads. The lanes of a subgroup hold the head's KV words (`MAXE = 4` words per lane at most), read a key row in one coalesced load and reduce the dot product with `subgroupAdd` (or `subgroupClusteredAdd` over 8/16/32 lanes when `KPI > 1`). Two keys per lane group per step; online softmax in base 2 per lane group, merged in shared memory (`s_acc` with a compile-time stride `256 / KPI`; the source notes a runtime stride made the kernel 2.4x slower on RADV).
* With `splits > 1`: keys `[split * chunk, min(keys, (split + 1) * chunk))` per z index; writes `(max, sum, acc[dim])` to `part[((listed * hq + h) * splits + split) * (dim + 2)]`.
* Grid: x = `hkv * ceil((hq / hkv) / 8)`, y = listed rows, z = splits. `dim <= 256`, a multiple of `KV_N`.

### `attention_combine`

Merges the per-split softmax states of `paged_attention` (flash decoding): max over splits with a non-zero sum, weights `exp2(max_s - max)`, output `sum_s acc_s * w_s / sum_s sum_s * w_s`. A split past the row's keys has sum 0 and adds nothing.

* Bindings: 0 `part`, 1 `o`, 2 `rowmap`. Push: `rows, hq, dim, splits, mapped` (20 bytes).
* Workgroup 128; `MAXS = 256` splits. Grid `[hq, listed rows, 1]`.

### `flash_attention`, `flash_attention_fp8` (body `flash_attention.glsl`)

Prefill attention: a block of up to `BQ = 16 * NSG` consecutive query rows of one sequence shares every K/V tile; `S = Q K^T` and `O += P V` run on cooperative matrices (f16 in, f32 out). Each subgroup owns 16 query rows and their online softmax; scores in base 2 (Q pre-scaled by `scale * log2(e)`). `CAUSAL = 0` (encoders): every row sees all keys of its sequence, and the fourth `blocks` value is the key count.

* Bindings: 0 `q`, 1 `kpool`, 2 `vpool`, 3 `o`, 4 `tables`, 5 `blocks [n, 4]` = (first row, rows, sequence, position of the first row).
* Push: `rows, hq, hkv, block_size, max_blocks, scale` (24 bytes). Spec: 0 `D` (64/128/256), 1 `NSG`, 2 `CAUSAL`.
* Workgroup 256 threads; K/V tiles of `BKV = 32` keys staged as f16 (fp8 caches decoded on load) in shared memory; 4 lanes per score row with `subgroupShuffleXor` reductions. Partial 16-row strips are written through shared staging.
* Grid `[hq, n, 1]`.

### `qkv_rope_store`, `qkv_rope_store_fp8` (body `qkv_rope_store.glsl`)

After the fused QKV projection, one workgroup per (head slot, row): query heads get the optional per-head RMS norm (bf16 weights `+ norm_offset`) and the rotary embedding ("rotate half" within the first `rot` dims) and go to `q`; key heads the same, then into the paged K cache; value heads straight into the V cache (f16 pairs, or four e4m3 bytes).

* Bindings: 0 `qkv`, 1 `positions`, 2 `cs` (rope table, `rot / 2` pairs per position), 3 `slots`, 4 `qn`, 5 `kn` (norm weights), 6 `q`, 7 `kpool`, 8 `vpool`.
* Push: `rows, hq, hkv, dim, eps, norm, rot, stride, norm_offset` (36 bytes).
* Workgroup 128 threads (each handles elements `t` and `t + 128`). Grid `[hq + 2 hkv, rows, 1]`. `dim <= 256`, a multiple of 4.

### `rope`

Rotary embedding in place on `x [rows, heads, dim]`, "rotate half" (NeoX/HF) layout; `cs[(pos * dim / 2 + i) * 2 + {0, 1}]` = cos/sin, computed on the CPU in f64. Bindings: 0 `x`, 1 `positions`, 2 `cs`. Push: `rows, heads, dim`. Workgroup 64. Grid `[ceil(dim / 2 / 64), heads, rows]`.

### `kv_store`

`pool[slots[r] * width / 2 + j] = packHalf2x16(src[r, 2j], src[r, 2j + 1])`. Bindings: 0 `src`, 1 `slots`, 2 `pool`. Push: `rows, width`. Workgroup 256. Grid `[ceil(width / 2 / 256), rows, 1]`.

## Linear attention (gated DeltaNet)

### `conv1d`

Causal depthwise convolution of a batch's rows, then SiLU (gated DeltaNet's short convolution): `y[r, c] = silu(sum_{j < K} w[c * K + j] * input(pos - (K - 1 - j)))`, where `input(q)` is batch row `r0 + q - p0` for `q >= p0`, else `state[(slot * (K - 1) + q + K - 1 - p0) * channels + c]`, and 0 for `q < 0`.

* Bindings: 0 `x` (rows of `stride`), 1 `w [channels, K]`, 2 `state [slots, K - 1, channels]`, 3 `info [rows, 3]` = (slot, `r0`, `p0`), 4 `positions`, 5 `y [rows, channels]`.
* Push: `rows, channels, stride`. Spec: 0 `K` (4). Workgroup 256. Grid `[ceil(channels / 256), rows, 1]`.

### `conv_state`

After `conv1d`: each sequence's state becomes its last `K - 1` inputs, updated in place (entry `j` reads entry `rows + j` of the old state or a batch row, so ascending `j` never reads a rewritten entry). Bindings: 0 `x`, 1 `state`, 2 `seqs [n, 5]` = (first row, rows, slot, first position, snapshot slot). A snapshot slot other than `~0` first writes, for each row `t` but the last, the window ending at row `t` into slot `snapshot + t` (read from the old state and the batch rows, so before the in-place update). Push: `seqs, channels, stride`. Spec: 0 `K`. Grid `[ceil(channels / 256), n, 1]`.

### `gated_delta`

The gated delta rule (Qwen3.5 linear attention), token by token, gated RMS norm fused. One workgroup of `D x SPLIT` threads per (value head, sequence); thread `(j, part)` owns rows `[part * D / SPLIT, (part + 1) * D / SPLIT)` of column `j` of the head's state `S [DK, DV]` in registers, and the column dot products are summed over the parts in shared memory:

```text
S *= exp(g);  delta_j = (v_j - S[:, j] . k) * beta;  S[:, j] += k * delta_j;
o_j = S[:, j] . q;  out_j = o_j / rms(o) * w_j * silu(z_j)
```

with q, k L2-normalised (q also divided by `sqrt(DK)`), `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)` (softplus returns `x` above 20). Value head `h` reads key head `h / (nv / nk)`, or `h % nk` with `tiled`.

* Bindings: 0 `conv`, 1 `proj`, 2 `a_log`, 3 `dt_bias`, 4 `norm_w`, 5 `state [slots, nv, DK, DV]`, 6 `seqs [n, 5]` (as in `conv_state`), 7 `out [rows, nv, DV]`. With a snapshot slot other than `~0`, after each row `t` but the last the threads also store their part of S into slot `snapshot + t`.
* Push: `nk, nv, channels, pstride, z_off, b_off, a_off, eps, tiled` (36 bytes). Spec: 0 `D` (128, `DK == DV == D`; the workgroup's x size), 1 `SPLIT` (`DELTA_SPLIT` = 4; its y size).
* Why the split: a whole column per thread took more than 128 VGPRs, so few waves fitted, and decode (which only streams the state in and out) reached a quarter of the memory bandwidth. With 32 values per thread, batch-64 decode of Qwen3.5-9B on the R9700 went from 962 to 1127 tok/s; `SPLIT = 8` measured slower (1.02 against 0.80 ms per call).
* A sequence whose first position is 0 starts from `S = 0`; the state is written back after its last token. Grid `[nv, n, 1]`.

## Elementwise and normalisation

### `embed`

`y[row, :] (+)= table[ids[row], :]`, bf16 table to f32 rows. Bindings: 0 `ids`, 1 `table`, 2 `y`. Push: `rows, dim, accumulate`. Workgroup 256 (one bf16 pair per thread). Grid `[ceil(dim / 2 / 256), rows, 1]`.

### `rmsnorm`

`y[row] = x[row] / sqrt(mean(x[row]^2) + eps) * (w + offset)`, `w` bf16; one workgroup per row; `y` may alias `x`. Bindings: 0 `x`, 1 `w`, 2 `y`. Push: `rows, dim, eps, offset`. Workgroup 256, shared-memory tree reduction. Grid: rows spread over x/y.

### `layernorm`

`y[row] = (x[row] - mean) / sqrt(var + eps) * w + b`, `w`, `b` f32 `[dim]`; one workgroup per row; `y` may alias `x`. Bindings: 0 `x`, 1 `w`, 2 `b`, 3 `y`. Push: `rows, dim, eps`. Workgroup 256. Grid: rows spread.

### `gelu`

In place: `op = 0` exact GELU (`x * 0.5 * (1 + erf(x / sqrt 2))`, erf by Abramowitz & Stegun 7.1.26), `op = 1` `tanh`, `op = 2` the tanh approximation (`gelu_pytorch_tanh`, argument clamped to +-15). Binding 0 `x`. Push: `n, op`. Workgroup 256. Grid: `ceil(n / 256)` spread over x/y.

### `silu_mul`

`out[row, i] = silu(gu[row, i]) * gu[row, inter + i]`. Bindings: 0 `gu`, 1 `out`. Push: `rows, inter`. Grid `[ceil(inter / 256), rows, 1]`.

### `gate_mul`

`x[r, i] *= sigmoid(g[r * gstride + goff + i * istride])` for `i < width`: the attention output gate (`istride` 1) and the shared expert's per-row gate (`istride` 0, `row_gate_mul`). Bindings: 0 `x`, 1 `g`. Push: `rows, width, gstride, goff, istride`. Grid `[ceil(width / 256), rows, 1]`.

### `gather_rows`

`out[i, :] = x[idx[i], :]`. Bindings: 0 `x`, 1 `idx`, 2 `out`. Push: `rows, width`. Grid `[ceil(width / 256), rows, 1]`.

### `argmax`

Per row, the first index of the largest value and its softmax probability. One workgroup of 256 threads per row: each thread strides over the row keeping a running maximum, its index and the sum of `exp(v - max)` (rescaled when the maximum moves), then a shared-memory tree combines the triples (lower index on equal maxima). Bindings: 0 `x`, 1 `out` (u32 pairs: index, probability bits). Push: `rows, n`. Grid `[1, rows, 1]`. A 248,320-wide row (Qwen3.5's vocabulary) is one pass over 1 MB per row.
