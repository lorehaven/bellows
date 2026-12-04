---
title: "API: matmul and weights"
parent: bellows-kernels
grand_parent: Crates
nav_order: 3
---

The weight description types and the matmul launchers. All matmuls compute `y[m, n] = x[m, :] . W[n, :]` (W in the HF `Linear` layout `[n, k]`), optionally plus a bias, optionally added onto `y`. `x` and `y` are f32. Byte layouts of every format are on [Weight formats](weight-formats.md); kernel choice on [Internals](internals.md#matmul-kernel-selection).

## `WeightFormat`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Bf16,
    Fp8 { bn: u32, bk: u32 },
    Int4 { group: u32 },
    Gguf { ty: u32 },
}
```

How a weight matrix `[n, k]` is stored.

| Variant | Data (`WeightRef::data`) | Scales (`WeightRef::scales`) | Constraints checked by the launchers |
|---|---|---|---|
| `Bf16` | bf16, two per u32 (element `2i` in the low half): `n * k * 2` bytes | not used | `k` even; `k % 8 == 0` except for the `Basic` kernel |
| `Fp8 { bn, bk }` | float8 e4m3 ("fn"), four per u32 (byte `i` = element `4j + i`): `n * k` bytes | f32 `[ceil(n / bn), ceil(k / bk)]`: per tensor (`bn = n, bk = k`), per output channel (`bn = 1, bk = k`) or per block (`128 x 128`) | `bn > 0`, `bk > 0`, `bk % 8 == 0`, `k % 8 == 0` |
| `Int4 { group }` | unsigned 4-bit, eight per u32 along k (`k = 8j + i` at bits `4i`): `n * k / 2` bytes | one u32 per row and group of `group` along k, `[n, ceil(k / group)]`, holding `packHalf2x16(scale, zero)`: `w = (q - zero) * scale` | `group > 0`, `group % 8 == 0`, `k % 8 == 0` |
| `Gguf { ty }` | llama.cpp GGUF blocks of ggml type `ty`, each row `k / qk` blocks in 4-byte aligned slots: `n * (k / qk) * slot` bytes | ignored (the launcher binds the i-quant tables buffer in that slot) | `ty` in [`GGUF_TYPES`](#gguf_types); `k % qk == 0`; [`prepare_gguf`](#kernelsprepare_gguf) called for `ty` |

The doc comment of `Int4` notes that GPTQ/compressed-tensors and AWQ checkpoints load into it (the repacking is in [bellows-model](../bellows-model/index.md)).

## Module `gguf_tables`

```rust
pub mod gguf_tables {
    pub const IQ2XXS_GRID: [u64; 256];
    pub const IQ3XXS_GRID: [u32; 256];
    pub const IQ4NL_VALUES: [i8; 16];
}
```

The lookup tables of the GGUF i-quants, copied from ggml (MIT, Copyright (c) 2023 Georgi Gerganov) as published in gguf-py; generated, not edited by hand.

* `IQ2XXS_GRID`: ggml's `iq2xxs_grid`, 256 entries of 8 magnitudes (each 8, 25 or 43); byte `i` of entry `e` is weight `i`.
* `IQ3XXS_GRID`: ggml's `iq3xxs_grid`, 256 entries of 4 magnitudes; byte `i` of entry `e` is weight `i`.
* `IQ4NL_VALUES`: ggml's `kvalues_iq4nl`, the 16 non-linear levels of IQ4_NL and IQ4_XS: `[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]`.

The kernels do not use these consts directly: `prepare_gguf` uploads them once as a 784-word buffer (see [Weight formats](weight-formats.md#the-i-quant-tables-buffer)). `bellows-model`'s CPU dequantiser uses them too.

## `GGUF_TYPES`

```rust
pub const GGUF_TYPES: [(u32, u32, u32); 12];
```

The GGUF types the kernels decode, as (ggml type id, weights per block `qk`, bytes per block slot):

| id | ggml type | `qk` | slot bytes | file block bytes |
|---|---|---|---|---|
| 2 | Q4_0 | 32 | 20 | 18 |
| 3 | Q4_1 | 32 | 20 | 20 |
| 6 | Q5_0 | 32 | 24 | 22 |
| 7 | Q5_1 | 32 | 24 | 24 |
| 8 | Q8_0 | 32 | 36 | 34 |
| 20 | IQ4_NL | 32 | 20 | 18 |
| 12 | Q4_K | 256 | 144 | 144 |
| 13 | Q5_K | 256 | 176 | 176 |
| 14 | Q6_K | 256 | 212 | 210 |
| 23 | IQ4_XS | 256 | 136 | 136 |
| 18 | IQ3_XXS | 256 | 100 | 98 |
| 16 | IQ2_XXS | 256 | 68 | 66 |

(The "file block bytes" column is ggml's block size, for reference; the slot is that size rounded up to a multiple of 4. The array holds only the first three columns.) Any other type id is refused with `"GGUF type {ty} has no kernel"`.

## `WeightRef`

```rust
#[derive(Debug, Clone, Copy)]
pub struct WeightRef<'a> {
    pub data: BufferSlice<'a>,
    /// Scales of the quantized formats.
    pub scales: Option<BufferSlice<'a>>,
    pub format: WeightFormat,
    /// f32 `[n]` added to every output row.
    pub bias: Option<BufferSlice<'a>>,
}

impl<'a> From<BufferSlice<'a>> for WeightRef<'a>;   // bf16, no scales, no bias
```

A weight matrix on the device as the matmul launchers take it. The launchers accept `impl Into<WeightRef<'a>>`, so a plain `BufferSlice` is a bf16 weight. `scales` is required for `Fp8` and `Int4`, unused for `Bf16` and ignored for `Gguf`. `bias` (f32, at least `n` floats) is added once to every output element, before accumulation; `moe_matmul` and the `Basic` kernel refuse a bias.

## `MatmulKind`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulKind {
    Auto,
    Basic,
    Matvec,
    Coop,
}
```

Which matmul kernel runs ([`matmul_with`](#kernelsmatmul_with) only; the other launchers use `Auto`).

* `Auto`: resolved in this order: `k % 8 != 0` -> `Basic`; `m <= 8` -> `Matvec`; cooperative matrices available and `k % 32 == 0` -> `Coop`; otherwise `Matvec` (in blocks of 8 rows). The doc comment ("matvec for up to 8 rows, else the GEMM if the device has cooperative matrices, else matvec in blocks of 8 rows") leaves out the first and the `k % 32` rules.
* `Basic`: the first, simple kernel (`matmul_bf16.comp`): bf16 only, no bias, no stride, any even `k`.
* `Matvec`: the matrix-vector kernel, 8 weights per thread step; `k % 8 == 0`; any format. Runs builds for 1, 2, 4 or 8 rows; more rows are processed in blocks of 8.
* `Coop`: the cooperative-matrix GEMM; `k % 32 == 0`; needs device support (`has_coop()`); any format.

## `Kernels::matmul`

```rust
pub fn matmul<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    w: impl Into<WeightRef<'a>>,
    y: BufferSlice<'a>,
    m: u32,
    n: u32,
    k: u32,
    accumulate: bool,
) -> Result<()>
```

`y[m, n] = x[m, :] . w[n, :]` (`+= ` with `accumulate`), plus `bias[n]` when the weight has one. `x` f32 `[m, k]`, `y` f32 `[m, n]`. Same as `matmul_with(MatmulKind::Auto, ...)`.

## `Kernels::matmul_with`

```rust
pub fn matmul_with<'a>(
    &'a self,
    kind: MatmulKind,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    w: impl Into<WeightRef<'a>>,
    y: BufferSlice<'a>,
    m: u32,
    n: u32,
    k: u32,
    accumulate: bool,
) -> Result<()>
```

`matmul` with an explicit kernel choice (benchmarks and tests). `ystride = n`.

## `Kernels::matmul_strided`

```rust
pub fn matmul_strided<'a>(
    &'a self,
    rec: &mut Recorder<'a>,
    x: BufferSlice<'a>,
    w: impl Into<WeightRef<'a>>,
    y: BufferSlice<'a>,
    m: u32,
    n: u32,
    k: u32,
    ystride: u32,
    accumulate: bool,
) -> Result<()>
```

`matmul` into columns of a wider output: rows of `y` are `ystride` floats apart, `y` starting at the first column of the range. Used for the parts of a fused weight stored in different formats. Kind `Auto`; if `Auto` resolves to `Basic` (`k % 8 != 0`), the call fails unless `ystride == n`.

### Checks and errors (all three)

In order; every error is `Error::Usage`:

| Condition | Message |
|---|---|
| `k` odd, `m == 0` or `ystride < n` | `matmul: odd k, no rows or ystride < n` |
| `x` under `m * k` floats | `matmul: x has B bytes, needs N` |
| `y` under `(m - 1) * ystride + n` floats | `matmul: y has B bytes, needs N` |
| fp8 blocks invalid | `matmul: bad fp8 blocks {bn} x {bk} for k {k}` |
| int4 group invalid | `matmul: bad int4 group {group} for k {k}` |
| GGUF type unknown | `GGUF type {ty} has no kernel` |
| GGUF `k % qk != 0` | `matmul: k {k} is not whole GGUF blocks of {qk}` |
| `data` under the format's byte size | `matmul: weight too small` |
| GGUF tables not uploaded (no `prepare_gguf` yet) | `gguf tables: GGUF type {ty} not prepared (Kernels::prepare_gguf)` |
| fp8/int4 without `scales` | `matmul: quantized weight without scales` |
| `scales` under `ceil(n / bn) * ceil(k / bk)` words | `matmul: scales has B bytes, needs N` |
| `bias` under `n` floats | `matmul: bias has B bytes, needs N` |
| `Matvec` with `k % 8 != 0` | `matvec: k must be a multiple of 8` |
| `Matvec`, GGUF type not prepared | `matvec: GGUF type {ty} not prepared (Kernels::prepare_gguf)` |
| `Coop` without device support | `matmul_coop: no device support` |
| `Coop`, GGUF type not prepared | `matmul_coop: GGUF type {ty} not prepared (Kernels::prepare_gguf)` |
| `Coop` with `k % 32 != 0` | `matmul_coop: k must be a multiple of 32` |
| `Coop`, no build matches | `matmul_coop: no build fits` (not reachable: the block build takes any `m` and `k % 32 == 0`) |
| `Basic` with non-bf16, a bias or `ystride != n` | `matmul: the basic kernel takes bf16 without bias only` |

`n` is not validated against zero; with `n == 0` the dispatch has zero workgroups and `Recorder::dispatch` refuses it.

## `Kernels::has_coop`

```rust
pub fn has_coop(&self) -> bool
```

Whether the cooperative-matrix GEMM was built: the device reports `float16` and a cooperative-matrix property with f16 inputs of size 16x16x16 (`DeviceInfo::coop_f16` contains `[16, 16, 16]`).

## `Kernels::prepare_gguf`

```rust
pub fn prepare_gguf(&mut self, types: &[u32], moe: bool) -> Result<()>
```

Builds the GGUF pipelines of the given ggml types; types already built are skipped. For each type:

* matvec builds for 1, 2, 4, 8 rows (`matvec_gguf{ty}x{nr}`, spec `[nr, ty]`);
* when `has_coop()`, the three GEMM builds (`matmul_coop_gguf{ty}_0`, `_1`, `_2` = strip, stack, block; spec `[wm, wn, sgm, sgn, bk, ty]`);
* with `moe`, the MoE matvec builds for 1 and 8 pairs (`moe_matvec_gguf{ty}x{nr}`, spec `[nr, ty]`). A type prepared earlier without `moe` gets its MoE builds on a later call with `moe = true`.

On the first call with a non-empty `types`, uploads the i-quant tables buffer (784 u32 words, 3136 bytes) with `Context::buffer_from`.

Errors: `"GGUF type {ty} has no kernel"` for a type outside `GGUF_TYPES` (types before it in the slice stay built); pipeline creation errors from `Context::kernel`. Takes `&mut self`: call it after `Kernels::new`, before sharing the `Kernels`.
