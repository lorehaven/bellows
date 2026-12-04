---
title: "API: attention"
parent: bellows-kernels
grand_parent: Crates
nav_order: 4
---

Rotary embedding, the KV-cache writes and the two attention kernels. The KV cache is paged: a cache *slot* is `block * block_size + offset in block`; each pool is u32 words `[slots, hkv, dim / KV_N]` (`KV_N` = 2 f16 values or 4 fp8 values per word); a sequence's *block table* row `tables[seq * max_blocks ..]` lists its block ids in order. Queries and outputs are f32 `[rows, hq, dim]`. Grouped-query attention: query head `h` reads KV head `h / (hq / hkv)`.

## `AttentionShape`

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionShape {
    pub rows: u32,
    pub hq: u32,
    pub hkv: u32,
    pub dim: u32,
    /// Tokens per KV block.
    pub block_size: u32,
    /// Columns of the block table.
    pub max_blocks: u32,
    pub scale: f32,
    /// Longest context (position + 1) of any row, to size the key splits.
    pub max_keys: u32,
    /// How the KV cache stores values.
    pub kv: KvFormat,
}
```

Shape of one attention call. `rows` = query rows in `q`/`out` (the whole batch, also when a row map lists only some); `hq`/`hkv` query and KV heads; `dim` head size; `scale` the softmax scale (usually `1 / sqrt(dim)`). `max_keys` only sizes the key splits of `paged_attention`; the flash launchers ignore it.

## `KvFormat`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFormat {
    /// Two f16 per uint.
    #[default]
    F16,
    /// Four float8 e4m3 per uint (scale 1, saturating at +-448), as vLLM's `--kv-cache-dtype fp8`.
    Fp8,
}

impl KvFormat {
    pub fn bytes(self) -> u64;   // bytes per cached value: F16 -> 2, Fp8 -> 1
}
```

Element type of the paged KV cache. Values are converted with round-to-nearest-even through f16 (`fp8_byte` in `common.glsl`); there is no per-tensor scale.

## `QkvLayout`

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QkvLayout {
    /// Leading dims of each q/k head that get the rotary embedding (the table has `rot / 2`
    /// pairs per position).
    pub rot: u32,
    /// Floats per input row (at least `(hq + 2 hkv) * dim`).
    pub stride: u32,
    /// Added to the q/k norm weights (1 for Qwen3.5).
    pub norm_offset: f32,
}
```

Where q/k/v sit in a projection row and how many dims rotate, for [`qkv_rope_store_with`](#kernelsqkv_rope_store_with). The q heads, k heads and v heads come first in each row; further columns (an output gate, say) may follow up to `stride`.

## `FLASH_MIN_ROWS`

```rust
pub const FLASH_MIN_ROWS: usize = 16;
```

Runs of at least this many consecutive positions of one sequence go to the prefill attention in [`attention_plan`](#attention_plan).

## `attention_plan`

```rust
pub fn attention_plan(rows: &[(u32, u32)], block_rows: Option<u32>) -> (Vec<u32>, Vec<u32>)
```

Splits a batch's rows, given as `(sequence, position)` per row index, between the two attention kernels. Returns `(blocks, mapped)`:

* Rows are scanned for runs where row `i + j` is `(seq, pos + j)`. With `block_rows = Some(b)`, a run of `FLASH_MIN_ROWS` or more rows becomes [`flash_attention`](#kernelsflash_attention) blocks of at most `b` rows, appended to `blocks` as four u32 each: (first row, rows, sequence, position of the first row).
* Every other row index (shorter runs, or every row when `block_rows` is `None`) is appended to `mapped`, for the `rowmap` of [`paged_attention`](#kernelspaged_attention).

Pure function, no GPU. `Some(0)` maps every row, like `None`. Pass `kernels.flash_block_rows(dim, kv)`.

```rust
use bellows_kernels::attention_plan;
// sequence 0: positions 0..20 (a prefill chunk); sequence 1: one decode row at position 41
let mut rows: Vec<(u32, u32)> = (0..20).map(|p| (0, p)).collect();
rows.push((1, 41));
let (blocks, mapped) = attention_plan(&rows, Some(64));
assert_eq!(blocks, [0, 20, 0, 0]);
assert_eq!(mapped, [20]);
let (blocks, mapped) = attention_plan(&rows, None);
assert!(blocks.is_empty() && mapped.len() == 21);
```

## `attention_scratch_bytes`

```rust
pub fn attention_scratch_bytes(hq: u32, dim: u32) -> u64
```

Bytes of attention scratch that allow every key split `paged_attention` may choose for `hq` heads of `dim`: `2 * 256 * hq * (dim + 2) * 4`. The scratch holds per (listed row, head, split) the base-2 softmax max, sum and `dim` accumulators. The launcher only splits while it has fewer than 256 workgroups, so `listed rows * splits <= 2 * 256`; with a smaller scratch it uses fewer splits.

## `Kernels::rope`

```rust
pub fn rope<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    positions: BufferSlice<'a>,
    table: BufferSlice<'a>,
    rows: u32,
    heads: u32,
    dim: u32,
) -> Result<()>
```

Rotary embedding in place on `x` f32 `[rows, heads, dim]` at `positions` u32 `[rows]`, "rotate half" (NeoX/HF) layout: pairs `(i, i + dim / 2)`. `table` f32: cos/sin pairs, `table[(pos * dim / 2 + i) * 2 + {0, 1}]`, as from `bellows_core::ops::rope_table(positions, dim, theta)`. Checks `x` and `positions` (`rope: x has B bytes, needs N`); `table` is not checked. Grid `[ceil(dim / 2 / 64), heads, rows]`.

## `Kernels::qkv_rope_store`

```rust
pub fn qkv_rope_store<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    qkv: BufferSlice<'a>,
    positions: BufferSlice<'a>,
    table: BufferSlice<'a>,
    slots: BufferSlice<'a>,
    norms: Option<(BufferSlice<'a>, BufferSlice<'a>, f32)>,
    q: BufferSlice<'a>,
    k_pool: BufferSlice<'a>,
    v_pool: BufferSlice<'a>,
    rows: u32,
    hq: u32,
    hkv: u32,
    dim: u32,
    kv: KvFormat,
) -> Result<()>
```

After the fused QKV projection `qkv` f32 `[rows, (hq + 2 hkv) * dim]`: each query head gets the per-head RMS norm (when `norms` = `(q weight, k weight, eps)`, both bf16 `[dim]`) and the rotary embedding, into `q` f32 `[rows, hq, dim]`; each key head the same, then into `k_pool` at `slots[r]`; each value head goes to `v_pool` at `slots[r]` unchanged. `positions` and `slots` are u32 `[rows]`. Same as `qkv_rope_store_with(..., QkvLayout { rot: dim, stride: (hq + 2 * hkv) * dim, norm_offset: 0.0 })`.

## `Kernels::qkv_rope_store_with`

```rust
pub fn qkv_rope_store_with<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    [qkv, positions, table, slots]: [BufferSlice<'a>; 4],
    norms: Option<(BufferSlice<'a>, BufferSlice<'a>, f32)>,
    q: BufferSlice<'a>,
    k_pool: BufferSlice<'a>,
    v_pool: BufferSlice<'a>,
    rows: u32,
    hq: u32,
    hkv: u32,
    dim: u32,
    kv: KvFormat,
    layout: QkvLayout,
) -> Result<()>
```

`qkv_rope_store` with partial rotary dims (`layout.rot`: only the first `rot` dims of each q/k head rotate, as pairs `(i, i + rot / 2)`; the table then has `rot / 2` pairs per position), a wider input row (`layout.stride`) and an offset added to the norm weights (`layout.norm_offset`).

Checks and errors:

| Condition | Message |
|---|---|
| `dim > 256` or `dim % 4 != 0` | `qkv_rope_store: bad head dim {dim}` |
| `rot > dim`, `rot` odd, or `stride < (hq + 2 hkv) * dim` | `qkv_rope_store: bad layout {layout:?} for dim {dim}` |
| `qkv` under `(rows - 1) * stride + (hq + 2 hkv) * dim` floats; `q` under `rows * hq * dim`; `positions`, `slots` under `rows` | `qkv_rope_store: <name> has B bytes, needs N` |
| a norm weight under `dim * 2` bytes | `qkv_rope_store: norm weight too small` |

`k_pool` and `v_pool` must be the same size and whole slots of `hkv * dim` values in format `kv` (`qkv_rope_store: KV pools of A and B bytes are not whole blocks of N bytes`); `table` is not checked. Without `norms` the `table` slice is bound in the two norm slots (unused). Push constants (36 bytes): `rows, hq, hkv, dim, eps, norm (0/1), rot, stride, norm_offset`. Grid `[hq + 2 hkv, rows, 1]`, 128 threads.

## `Kernels::kv_store`

```rust
pub fn kv_store<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    src: BufferSlice<'a>,
    slots: BufferSlice<'a>,
    pool: BufferSlice<'a>,
    rows: u32,
    width: u32,
    kv: KvFormat,
) -> Result<()>
```

`pool[slots[r], :] = f16(src[r, :])` for `rows` rows of `width` values: `src` f32 `[rows, width]`, `pool` u32 `[slots, width / 2]`. f16 caches only: `kv` must be `KvFormat::F16` (`kv_store: writes f16 caches only (fp8 caches are written by qkv_rope_store)`), so an fp8 pool cannot be corrupted by mistake; the models write through `qkv_rope_store`. Errors also: `kv_store: odd width`; `src`/`slots` size; a `pool` that is not whole rows of `width` f16 values. Grid `[ceil(width / 2 / 256), rows, 1]`.

## `Kernels::paged_attention`

```rust
pub fn paged_attention<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    q: BufferSlice<'a>,
    k_pool: BufferSlice<'a>,
    v_pool: BufferSlice<'a>,
    out: BufferSlice<'a>,
    info: BufferSlice<'a>,
    tables: BufferSlice<'a>,
    rowmap: Option<(BufferSlice<'a>, u32)>,
    scratch: Option<BufferSlice<'a>>,
    shape: AttentionShape,
) -> Result<()>
```

Causal attention of query rows over the paged KV cache: one row per decode, or the rows of a prefill chunk. Row `r` belongs to sequence `info[2r]` at position `info[2r + 1]` and attends that sequence's keys `0 ..= position`.

* `q`, `out`: f32 `[rows, hq, dim]`. `info`: u32 `[rows, 2]`. `tables`: u32 `[seqs, max_blocks]`. Pools: `[slots, hkv, dim / KV_N]` in `shape.kv`.
* `rowmap = Some((map, n))`: only the `n` row indices in `map` (u32) are computed; the others are left alone (they are done by `flash_attention`). `n == 0` records nothing and returns `Ok(())`.
* `scratch`: with it, few rows over long contexts are split along the keys into up to 256 ranges (flash decoding) and a second dispatch (`attention_combine`) merges them; size it with [`attention_scratch_bytes`](#attention_scratch_bytes). A smaller scratch reduces the splits; `None` means no splits.

Checks and errors:

| Condition | Message |
|---|---|
| `dim > 256`, `dim % 4 != 0`, `hkv == 0`, `hq % hkv != 0` or `block_size == 0` | `paged_attention: bad shape {shape:?}` |
| `q`/`out` under `rows * hq * dim` floats, `info` under `rows * 2`, `tables` under `max_blocks`, `rowmap` under `n` | `paged_attention: <name> has B bytes, needs N` |

`k_pool` and `v_pool` must be the same size and whole blocks of `block_size * hkv * dim` values in format `kv` (`paged_attention: KV pools of A and B bytes are not whole blocks of N bytes`); `tables` is checked for one row only, and block ids inside it are device data (not checked). `hq == 0` is a bad shape. Split choice, push constants and grids are on [Internals](internals.md#paged-attention-splits-and-builds).

## `Kernels::flash_block_rows`

```rust
pub fn flash_block_rows(&self, dim: u32, kv: KvFormat) -> Option<u32>
```

Query rows per `flash_attention` block (`16 * max(256 / subgroup_size, 1)`, so 64 with 64-lane subgroups and 128 with 32-lane ones), or `None` if the device has no causal prefill build for heads of `dim` in format `kv`. Builds exist only for `dim` 64, 128 and 256, only with fp16 cooperative matrices 16x16x16 and subgroups of at least 16 lanes, and only where the kernel's shared memory fits `max_shared_memory`.

## `Kernels::flash_attention`

```rust
pub fn flash_attention<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    q: BufferSlice<'a>,
    k_pool: BufferSlice<'a>,
    v_pool: BufferSlice<'a>,
    out: BufferSlice<'a>,
    tables: BufferSlice<'a>,
    blocks: BufferSlice<'a>,
    n: u32,
    shape: AttentionShape,
) -> Result<()>
```

Prefill attention for `n` blocks of consecutive query rows: `blocks` u32 `[n, 4]` = (first row, rows `<= flash_block_rows`, sequence, position of the first row), as produced by `attention_plan`. Writes those rows of `out` (f32 `[rows, hq, dim]`); rows not in a block are untouched. Causal: row `first + i` sees keys `0 ..= position + i`. Both products run on cooperative matrices (f16 inputs, f32 accumulation); scores in base 2.

Checks and errors:

| Condition | Message |
|---|---|
| no build for `dim` in this format | `flash_attention: no build for head dim {dim} (causal true, {kv:?})` |
| `hkv == 0`, `hq % hkv != 0` or `block_size == 0` | `flash_attention: bad shape {shape:?}` |
| `q`/`out` under `rows * hq * dim`, `blocks` under `n * 4`, `tables` under `max_blocks` | `flash_attention: <name> has B bytes, needs N` |

`n == 0` returns `Ok(())` after the checks. `shape.max_keys` is ignored. Push constants (24 bytes): `rows, hq, hkv, block_size, max_blocks, scale`. Grid `[hq, n, 1]`, 256 threads.

## `Kernels::flash_attention_bidirectional`

```rust
pub fn flash_attention_bidirectional<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    q: BufferSlice<'a>,
    k_pool: BufferSlice<'a>,
    v_pool: BufferSlice<'a>,
    out: BufferSlice<'a>,
    tables: BufferSlice<'a>,
    blocks: BufferSlice<'a>,
    n: u32,
    shape: AttentionShape,
) -> Result<()>
```

`flash_attention` without the causal mask (encoders): every row sees all keys of its sequence, and the fourth value of each `blocks` entry is the sequence's key count instead of a position. f16 KV only: with `KvFormat::Fp8` the call fails with `flash_attention: no build for head dim {dim} (causal false, Fp8)`. A key count of 0 runs no key tile and writes zeros for those rows. The pools are checked as in `paged_attention`.
