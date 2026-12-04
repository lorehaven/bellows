---
title: Internals
parent: bellows-core
grand_parent: Crates
nav_order: 4
---

Design notes that matter when you compare GPU output with these ops or read checkpoint bytes.

## Number formats

| Format | Bits (sign / exponent / mantissa) | Bias | Largest finite | Infinity | NaN |
|---|---|---|---|---|---|
| `f32` | 1 / 8 / 23 | 127 | 3.4028235e38 | yes | yes |
| bf16 | 1 / 8 / 7 (the upper 16 bits of an `f32`) | 127 | 3.3895314e38 (`0x7f7f`) | `0x7f80` | exponent all ones, mantissa ≠ 0 |
| f16 (IEEE binary16) | 1 / 5 / 10 | 15 | 65504 (`0x7bff`) | `0x7c00` | exponent 31, mantissa ≠ 0 |
| float8 e4m3 "fn" | 1 / 4 / 3 | 7 | 448 (`0x7e`) | none | `0x7f`, `0xff` only |

Every format is read and written little-endian in tensor bytes (`to_f32`, `bytes_f32`).

### Rounding

| Function | Rounding | Overflow | NaN |
|---|---|---|---|
| `f32_to_bf16` | nearest, ties to even (integer add of `0x7fff + lsb`) | to ±infinity | sign and upper payload kept, quiet bit `0x40` set |
| `f32_to_f16` | nearest, ties to even, also for subnormal results | to ±infinity (from 65520 up) | `0x7e00` with sign |
| `f32_to_f8e4m3` | nearest, ties to even (in `f64`) | saturates to ±448 | `0x7f` |

The f16 behaviour is chosen to equal GLSL `packHalf2x16` on RADV, which the kernels use to store f16 values (`kv_store.comp`, `qkv_rope_store.glsl`, `common.glsl`, `weights.glsl` in bellows-kernels); the CPU reference therefore produces the same bits as the GPU. The e4m3 behaviour (saturation, `fn` variant without infinities) is that of the safetensors `F8_E4M3` dtype.

## Data layouts used by `ops`

| Op | Input layouts | Output |
|---|---|---|
| `matmul_t` | `x [m, k]`, `w [n, k]` (HF Linear `[out, in]`) | `[m, n]` |
| `rmsnorm`, `layernorm` | `x [rows, dim]`, `w [dim]` (`b [dim]`) | `[rows, dim]` |
| `rope_table*` | - | `[positions][dim/2][cos, sin]` |
| `rope` | `x [rows, heads, dim]`, `positions [rows]` | in place |
| `attention*` | `q [rows, hq, dim]`, `k`, `v [positions, hkv, dim]` | `[rows, hq, dim]` |
| `silu_mul` | `gu [rows, 2·inter]` (gate first, then up) | `[rows, inter]` |

Rotary embeddings use the rotate-half pairing (`i` with `i + dim/2`), as HF transformers' `rotate_half` does. Interleaved pairing (`i` with `i + 1`) is not provided.

## Precision

* Sums (`matmul_t` dot products, norms, attention scores, softmax denominators) accumulate in `f32` in index order. GPU kernels that sum in a different order or in f16 differ by rounding, so compare with `max_abs_diff` and a tolerance.
* Rotary tables are computed in `f64` and rounded to `f32` once. The inverse frequencies are first rounded through `f32` to match HF, which computes them in float32.
* `gelu` and `erf` use `f64`. `erf` is a fitted approximation (Numerical Recipes `erfc`, relative error below 1.2e-7), so `gelu` can differ from torch in the last bit or two.

## Threading

Only `matmul_t` is threaded: it uses `std::thread::scope` with `available_parallelism()` threads (4 when unknown) over chunks of output columns. Each thread writes its own contiguous chunk of a transposed buffer, so there is no locking and the result does not depend on the thread count. Called from many threads at once, each call starts its own threads; there is no pool.

## Limits

* Shapes are `usize` and checked only where the API page lists an assertion. Large reference runs (a whole model on the CPU in `bellows-model`) are slow by design: `attention` is O(rows · keys · hq · dim) with no tiling, and every op allocates its output.
