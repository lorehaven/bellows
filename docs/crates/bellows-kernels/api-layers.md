---
title: "API: layers"
parent: bellows-kernels
grand_parent: Crates
nav_order: 5
---

Embeddings, norms, activations, gating, gathering, the gated DeltaNet (linear attention) kernels and the mixture-of-experts kernels. All values f32 unless stated; ids, positions and index tables u32. `B`/`N` in error texts are byte counts (`N = elements * 4`).

## `Kernels::embed`

```rust
pub fn embed<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    ids: BufferSlice<'a>,
    table: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    dim: u32,
) -> Result<()>
```

`out[r, :] = table[ids[r], :]`: `ids` u32 `[rows]`, `table` bf16 `[vocab, dim]` (two per u32), `out` f32 `[rows, dim]`. Errors: `embed: odd dim`; `ids` under `rows`, `out` under `rows * dim` (`embed: <name> has B bytes, needs N`). `table` must be whole rows of `dim` bf16 values (`embed: a table of B bytes is not rows of DIM bf16 values`); the id range is not checked. Push (12 bytes): `rows, dim, accumulate`. Grid `[ceil(dim / 2 / 256), rows, 1]`.

## `Kernels::embed_add`

```rust
pub fn embed_add<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    ids: BufferSlice<'a>,
    table: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    dim: u32,
) -> Result<()>
```

`embed`, adding to `out` instead of overwriting it (learned position embeddings of encoder models).

## `Kernels::rmsnorm`

```rust
pub fn rmsnorm<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    weight: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<()>
```

`out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * weight` for `rows` rows of `dim`, `weight` bf16 `[dim]`. `out` may be `x`. Same as `rmsnorm_offset(..., 0.0)`.

## `Kernels::rmsnorm_offset`

```rust
pub fn rmsnorm_offset<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    weight: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    dim: u32,
    eps: f32,
    offset: f32,
) -> Result<()>
```

`rmsnorm` scaling by `weight + offset` (Qwen3.5 norms are `1 + w`: `offset = 1.0`). Errors: `x`/`out` under `rows * dim` (`rmsnorm: ...`), `rmsnorm: weight too small` (under `dim * 2` bytes). Push (16 bytes): `rows, dim, eps, offset`. One 256-thread workgroup per row; rows spread over x and y of the grid.

## `Kernels::layernorm`

```rust
pub fn layernorm<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    weight: BufferSlice<'a>,
    bias: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<()>
```

`out[r] = (x[r] - mean) / sqrt(var + eps) * weight + bias` (population variance), `weight` and `bias` f32 `[dim]`. `out` may be `x`. Errors: `x`, `out` under `rows * dim`; `weight`, `bias` under `dim` (`layernorm: ...`). Push (12 bytes): `rows, dim, eps`. One workgroup per row.

## `Kernels::gelu`

```rust
pub fn gelu<'a>(&'a self, rec: &mut Recorder<'a>, x: BufferSlice<'a>, n: u32) -> Result<()>
```

Exact (erf) GELU of `n` values in place: `x * 0.5 * (1 + erf(x / sqrt(2)))`, erf by Abramowitz & Stegun 7.1.26 (absolute error below 1.5e-7). Error: `activation: x has B bytes, needs N` (the kernel name in the text is `activation` for all three activations). Push (8 bytes): `n, op` (`op` 0).

## `Kernels::gelu_tanh`

```rust
pub fn gelu_tanh<'a>(&'a self, rec: &mut Recorder<'a>, x: BufferSlice<'a>, n: u32) -> Result<()>
```

The tanh approximation of GELU (`gelu_pytorch_tanh`) of `n` values in place: `0.5 x (1 + tanh(clamp(sqrt(2/pi) (x + 0.044715 x^3), -15, 15)))`. `op` 2.

## `Kernels::tanh`

```rust
pub fn tanh<'a>(&'a self, rec: &mut Recorder<'a>, x: BufferSlice<'a>, n: u32) -> Result<()>
```

`tanh` of `n` values in place. `op` 1.

## `Kernels::silu_mul`

```rust
pub fn silu_mul<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    gu: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    inter: u32,
) -> Result<()>
```

`out[r, i] = silu(gu[r, i]) * gu[r, inter + i]`: `gu` is the fused gate|up projection `[rows, 2 * inter]`, `out` `[rows, inter]`. Errors: `gu` under `rows * inter * 2`, `out` under `rows * inter`. Grid `[ceil(inter / 256), rows, 1]`.

## `Kernels::gate_mul`

```rust
pub fn gate_mul<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    g: BufferSlice<'a>,
    rows: u32,
    width: u32,
    gstride: u32,
    goff: u32,
) -> Result<()>
```

`x[r, i] *= sigmoid(g[r * gstride + goff + i])` for `i < width`: an output gate read from columns of a wider row (Qwen3.5's gated attention). Errors: `x` under `rows * width`, `g` under `(rows - 1) * gstride + goff + width`. Push (20 bytes): `rows, width, gstride, goff, 1`.

## `Kernels::row_gate_mul`

```rust
pub fn row_gate_mul<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    g: BufferSlice<'a>,
    rows: u32,
    width: u32,
) -> Result<()>
```

`x[r, i] *= sigmoid(g[r])` for `i < width`: one gate per row (Qwen3.5-MoE's shared expert). The `gate_mul` shader with element stride 0. Errors: `x` under `rows * width`, `g` under `rows`. Push: `rows, width, 1, 0, 0`.

## `Kernels::gather_rows`

```rust
pub fn gather_rows<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    idx: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    width: u32,
) -> Result<()>
```

`out[i, :] = x[idx[i], :]` for `rows` rows of `width` (picking the last row of each sequence before the LM head, for example). Errors: `idx` under `rows`, `out` under `rows * width`. `x` and the index range are not checked.

## `Kernels::argmax`

```rust
pub fn argmax<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    out: BufferSlice<'a>,
    rows: u32,
    n: u32,
) -> Result<()>
```

Greedy pick per row of `x` (`rows` x `n` floats): `out[2r]` is the first index of the largest value and `out[2r + 1]` the f32 bits of its softmax probability (`1 / sum(exp(v - max))`). NaN values are skipped; a row with no number gives index 0 (as `bellows_core::ops::argmax`) and probability 0. The MTP head uses it to read back 8 bytes per draft instead of the logits. Errors: `n = 0`, `x` under `rows * n`, `out` under `2 * rows`. Test: `argmax_matches_reference`.

## `CONV_KERNEL`, `DELTA_HEAD_DIM`, `DELTA_SPLIT`

```rust
pub const CONV_KERNEL: u32 = 4;
pub const DELTA_HEAD_DIM: u32 = 128;
pub const DELTA_SPLIT: u32 = 4;
```

Width of the short convolution and key/value head size of gated DeltaNet layers. They are specialization constants of the one build of `conv1d`/`conv_state` and `gated_delta`; models with other sizes are not supported. `DELTA_SPLIT` is the number of threads per state column in `gated_delta` (its workgroup is `DELTA_HEAD_DIM x DELTA_SPLIT`): each holds `DELTA_HEAD_DIM / DELTA_SPLIT` state values, so more waves fit than with a whole column per thread (see [Shaders](shaders.md#gated_delta)).

## `Kernels::conv1d`

```rust
pub fn conv1d<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    [x, w, state, info, positions, out]: [BufferSlice<'a>; 6],
    rows: u32,
    channels: u32,
    stride: u32,
) -> Result<()>
```

Causal depthwise convolution of width `CONV_KERNEL` (K = 4) followed by SiLU, over the first `channels` floats of `rows` rows of `stride` floats, continuing each sequence from its state:

* `x`: rows of `stride` floats (the projection output); `w`: f32 `[channels, K]`.
* `state`: f32 `[slots, K - 1, channels]`: a sequence's inputs at positions `p0 - 3 .. p0 - 1` (oldest first), `p0` being its first position in this batch. Inputs before position 0 count as zero.
* `info`: u32 `[rows, 3]` = (state slot, first row of the row's sequence in this batch, `p0`); a sequence's rows are consecutive positions.
* `positions`: u32 `[rows]`, each row's position.
* `out`: f32 `[rows, channels]`: `silu(sum_j w[c, j] * input[pos - (K - 1 - j)])`.

Errors: `conv1d: stride below channels`; `x` under `(rows - 1) * stride + channels`, `w` under `channels * 4`, `info` under `rows * 3`, `out` under `rows * channels`. `state` and `positions` are not checked. Push (12 bytes): `rows, channels, stride`. Grid `[ceil(channels / 256), rows, 1]`.

## `SEQ_RUN`, `NO_SNAPSHOT`

```rust
pub const SEQ_RUN: u32 = 5;
pub const NO_SNAPSHOT: u32 = u32::MAX;
```

Words per sequence run of `conv_state` and `gated_delta` (first row, rows, state slot, first position, snapshot slot), and the snapshot slot of a run that keeps no per-row states. Snapshots let a speculative pass be rolled back to its last accepted row (`DenseModel::rewind` in bellows-model copies a snapshot slot over the sequence's slot).

## `Kernels::conv_state`

```rust
pub fn conv_state<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    state: BufferSlice<'a>,
    seqs: BufferSlice<'a>,
    n: u32,
    channels: u32,
    stride: u32,
) -> Result<()>
```

After `conv1d`: each sequence's state becomes its last `K - 1` inputs. `seqs` u32 `[n, SEQ_RUN]` = (first row, rows, state slot, first position, snapshot slot). Updated in place; entries before position 0 become zero. A snapshot slot other than `NO_SNAPSHOT` (a pass with draft rows) also gets, in slot `snapshot + t`, the state as it is after row `t`, for every row but the last (written before the slot itself is updated). Must be recorded after the `conv1d` that reads the old state. Error: `seqs` under `n * SEQ_RUN`; `x`, `state` and `stride >= channels` are not checked. Grid `[ceil(channels / 256), n, 1]`.

## `DeltaShape`

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaShape {
    pub k_heads: u32,
    pub v_heads: u32,
    /// Channels of the convolution output: `2 * k_heads * dim + v_heads * dim`.
    pub channels: u32,
    /// Floats per projection row, and where z `[v_heads, dim]`, b and a `[v_heads]` start.
    pub pstride: u32,
    pub z_off: u32,
    pub b_off: u32,
    pub a_off: u32,
    pub eps: f32,
    /// Value heads in llama.cpp's tiled order (GGUF): head h reads key head `h % k_heads`
    /// instead of `h / (v_heads / k_heads)`.
    pub tiled: bool,
}
```

Sizes and offsets of a gated DeltaNet layer for `gated_delta` (`dim` = `DELTA_HEAD_DIM`). `eps` is the epsilon of the gated RMS norm of the output.

## `Kernels::gated_delta`

```rust
pub fn gated_delta<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    buffers: [BufferSlice<'a>; 8],
    n: u32,
    shape: DeltaShape,
) -> Result<()>
```

The gated delta rule (Qwen3.5's linear attention) over each of `n` sequences' rows, token by token, with the gated RMS norm of the output fused in. `buffers = [conv, proj, a_log, dt_bias, norm_w, state, seqs, out]`:

| Buffer | Layout |
|---|---|
| `conv` | f32 `[rows, channels]` = (q `[k_heads, D]`, k `[k_heads, D]`, v `[v_heads, D]`), the `conv1d` output |
| `proj` | f32 rows of `pstride` floats holding z `[v_heads, D]` at `z_off`, b `[v_heads]` at `b_off`, a `[v_heads]` at `a_off` |
| `a_log`, `dt_bias` | f32 `[v_heads]` |
| `norm_w` | f32 `[D]` (shared by all heads) |
| `state` | f32 `[slots, v_heads, D, D]` (in/out) |
| `seqs` | u32 `[n, SEQ_RUN]` = (first row, rows, state slot, first position, snapshot slot); a sequence starting at position 0 starts from a zero state; a snapshot slot other than `NO_SNAPSHOT` also gets the state after each row but the last, in slots `snapshot + row` of `state` |
| `out` | f32 `[rows, v_heads, D]` |

Per token and value head `h` (key head `kh = h / (v_heads / k_heads)`, or `h % k_heads` with `tiled`): q and k L2-normalised (epsilon 1e-6; q also divided by `sqrt(D)`), `beta = sigmoid(b)`, `g = -exp(a_log) * softplus(a + dt_bias)`; `S *= exp(g)`; `delta = (v - S^T k) * beta`; `S += k delta^T`; `o = S^T q`; `out = o / rms(o) * norm_w * silu(z)` (RMS with `eps`).

Errors: `gated_delta: bad shape {shape:?}` unless `k_heads > 0`, `v_heads % k_heads == 0` and `channels == (2 k_heads + v_heads) * 128`; `gated_delta: offsets outside the row {shape:?}` unless `z_off + v_heads * 128`, `b_off + v_heads` and `a_off + v_heads` are all `<= pstride`; `seqs` under `n * SEQ_RUN`. The other seven buffers are not size-checked. Push (36 bytes): `k_heads, v_heads, channels, pstride, z_off, b_off, a_off, eps, tiled`. Grid `[v_heads, n, 1]`, 128 threads; each thread keeps one column of the 128x128 state in registers.

## `MOE_MAX_EXPERTS`, `MOE_MAX_TOP_K`

```rust
pub const MOE_MAX_EXPERTS: u32 = 1024;
pub const MOE_MAX_TOP_K: u32 = 16;
```

Most experts and most experts per token `moe_route` takes (its per-thread arrays are sized for these). The doc comment sits on `MOE_MAX_EXPERTS` and describes both.

## `MoeShape`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeShape {
    /// Token rows; there are `rows * top_k` (row, expert) pairs.
    pub rows: u32,
    pub experts: u32,
    pub top_k: u32,
    /// Capacity of each expert's pair list (at least `rows`: a row picks an expert once).
    pub cap: u32,
}
```

Shape of a mixture-of-experts layer's batch for the `moe_*` launchers. A pair id is `row * top_k + slot`.

## `Kernels::moe_route`

```rust
pub fn moe_route<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    logits: BufferSlice<'a>,
    weights: BufferSlice<'a>,
    lists: BufferSlice<'a>,
    counts: BufferSlice<'a>,
    shape: MoeShape,
    renorm: bool,
) -> Result<()>
```

Mixture-of-experts routing. Records a `zero_u32` dispatch over the first `experts` words of `counts`, then `moe_route` (one 64-thread workgroup per row: the softmax of `logits` `[rows, E]`, its top `k` (ties go to the lower expert index, as `torch.topk`), renormalised to sum to 1 when `renorm`, into `weights` f32 `[rows, top_k]`; each pair id `row * top_k + slot` is appended to its expert's list `lists` u32 `[E, cap]` with an atomic counter in `counts` u32 `[E]`. Order within a list is arbitrary. Last, `moe_tiles` builds the matvec's tile table behind the counts, so `counts` holds `experts` counts and then at most `moe_tile_grid`'s slot count (never more than `rows * top_k + experts`) table words: allocate `2 * experts + rows * top_k + 8` u32.

Errors: `moe_route: bad shape {shape:?}` unless `0 < experts <= 1024`, `0 < top_k <= min(16, experts)` and `cap >= rows`; `logits` under `rows * experts`, `weights` under `rows * top_k`, `lists` under `experts * cap`, `counts` under `experts` plus the table's slots. Push (20 bytes): `rows, experts, top_k, cap, renorm`. Grid `[rows, 1, 1]`.

## `Kernels::moe_matmul`

```rust
pub fn moe_matmul<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    w: impl Into<WeightRef<'a>>,
    y: BufferSlice<'a>,
    [lists, counts]: [BufferSlice<'a>; 2],
    shape: MoeShape,
    n: u32,
    k: u32,
    xdiv: u32,
    accumulate: bool,
) -> Result<()>
```

The experts' matmuls after `moe_route`. `w` stacks every expert's `[n, k]` weight into one `[E * n, k]` matrix (expert `e`'s row `j` is row `e * n + j`; scales stacked the same way); any [`WeightFormat`](api-matmul.md#weightformat). For each pair in each expert's list: `y[pair, :] (+)= W_e . x[pair / xdiv, :]`. `xdiv = top_k` reads the token rows (`x` `[rows, k]`, the layer input); `xdiv = 1` reads the pairs' own rows (`x` `[rows * top_k, k]`, after the activation). `y` f32 has `rows * top_k` rows of `n`. Uses the 1-pair build when `rows * top_k <= 2 * experts` (decode), else the 8-pair build.

Errors:

| Condition | Message |
|---|---|
| `k % 8 != 0`, `rows == 0`, or `xdiv` not 1 or `top_k` | `moe_matmul: bad k {k} or xdiv {xdiv}` |
| `w.bias` set | `moe_matmul: no bias` |
| `x`/`y` too small | `moe_matmul: <name> has B bytes, needs N` |
| fp8 `bk % 8 != 0` or blocks that cut an expert (`bn != 1` and `n % bn != 0`) | `moe_matmul: fp8 blocks {bn} x {bk} cut experts of {n} rows` |
| int4 `group % 8 != 0` | `moe_matmul: bad int4 group {group}` |
| GGUF type unknown / `k % qk != 0` | `GGUF type {ty} has no kernel` / `moe_matmul: k {k} is not whole GGUF blocks of {qk}` |
| weight data too small | `moe_matmul: weight too small` |
| fp8/int4 without scales; scales too small | `moe_matmul: quantized weight without scales`; `moe_matmul: scales has B bytes, needs N` |
| GGUF type not prepared with `moe = true` | `gguf tables: ...` or `moe_matmul: GGUF type {ty} not prepared (Kernels::prepare_gguf)` |

Zero block sizes are refused like the other bad formats (`moe_matmul: fp8 blocks 0 x 8 cut experts of N rows`, `moe_matmul: bad int4 group 0`). `lists`, `counts` and `top_k <= experts` are not checked here. Push (48 bytes): the 36 matmul bytes (`m = pairs`, `has_bias = 0`, `ystride = n`) plus `cap, xdiv, experts`.

Which kernel runs: from 6 pairs per expert on average (`rows * top_k >= 6 * experts`), on a device with cooperative matrices and with `k % 32 == 0`, the GEMM (`moe_coop_*`, 128 x 128 tiles, f16 inputs and f32 accumulation as in [`matmul_coop`](api-matmul.md)); grid `[x, y, experts]` with `x * y >= ceil(rows / 128) * ceil(n / 128)` (split by the device's x limit), tiles past an expert's count exit. Otherwise the matvec, with `NR` pairs per workgroup: 1 up to 0.5 pairs per expert (16 rows of top 8 over 256 experts), 2 up to 1.5, 4 up to 6, 8 beyond (only without the GEMM); one workgroup per 4 columns and tile (an expert's next `NR` pairs, read from the tile table `moe_route` leaves in `counts` behind the counts), grid `[ceil(n / 4), y, z]` with `y * z >=` the tile bound `ceil((pairs + min(experts, pairs) * (NR - 1)) / NR)` (`y` at most 65 535); tiles past the last exit. `BELLOWS_MOE_GEMM=0` keeps the matvec. Measured with `examples/moe_bench.rs` (256 experts of Qwen3.5-35B-A3B's shapes, `Q4_K` gate\|up plus `Q6_K` down) on ossiriand (R9700), gate\|up plus down in microseconds per layer:

| rows (top 8) | 1 | 8 | 32 | 48 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|
| matvec, best `NR` | 67 | 449 | 1513 | 2041 | 1885 | 2117 | 3532 | 6046 |
| GEMM | 57 | 377 | 1466 | 3045 | 2578 | 2520 | 2614 | 2636 |

(The GEMM column below 48 rows is the default build, i.e. the matvec.) The GEMM wins from about 192 rows, 6 pairs per expert; on lorien (7900 XTX) the crossover measured about 8. Before the tile table the GEMM looked ahead from 1.5 (2.1 against 2.7 ms at 48 rows). With Qwen3-30B-A3B int4 (128 experts, top 8) on lorien the GEMM prefilled 2.9x (512-token prompts) to 4.6x (batch 8) faster than the old matvec. The narrower 64 x 32 tile was slower than the block at every size from 32 pairs per expert.

## `Kernels::moe_uses_gemm`

```rust
pub fn moe_uses_gemm(&self, w: &WeightRef<'_>, pairs: u32, experts: u32, k: u32) -> bool
```

Whether `moe_matmul` with this weight, `pairs = rows * top_k`, `experts` and input width `k` runs on the GEMM (rule above, `BELLOWS_MOE_GEMM` included). For tests and profiling.

## `Kernels::moe_combine`

```rust
pub fn moe_combine<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    h: BufferSlice<'a>,
    y: BufferSlice<'a>,
    weights: BufferSlice<'a>,
    rows: u32,
    dim: u32,
    top_k: u32,
) -> Result<()>
```

`h[r, :] += sum_s weights[r, s] * y[r * top_k + s, :]`: the experts' outputs mixed into the residual. Errors: `h` under `rows * dim`, `y` under `rows * top_k * dim`. `weights` is not checked. Grid `[ceil(dim / 256), rows, 1]`.
