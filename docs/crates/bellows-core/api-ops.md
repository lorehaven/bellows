---
title: "API: ops"
parent: bellows-core
grand_parent: Crates
nav_order: 3
---

Module `bellows_core::ops` (`crates/bellows-core/src/ops.rs`): "CPU reference ops on row-major f32 slices." Items in source order. Shapes are written `[a, b, c]`, row-major, last index fastest.

General rules for the whole module:

* Inputs are not validated beyond the `assert_eq!` calls listed per function. A slice that is too short panics with Rust's index-out-of-bounds message; a slice that is too long is usually ignored past what is read.
* Nothing allocates on the GPU, touches files or keeps state. Only `matmul_t` starts threads.
* No function is `#[must_use]`; ignoring a returned `Vec` is not a compiler warning.

## `matmul_t`

```rust
pub fn matmul_t(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32>
```

"`y[m, n] = sum_k x[m, k] * w[n, k]` (w in the HF Linear layout `[out, in]`), threaded over n."

* `x`: `[m, k]`; `w`: `[n, k]`; result: `[m, n]`.
* Panics: `assert_eq!(x.len(), m * k)` and `assert_eq!(w.len(), n * k)`. `m == 0` or `n == 0` returns an empty vector.
* Threads: `std::thread::available_parallelism()` (4 when that fails); the `n` output columns are split into `n.div_ceil(threads)` sized chunks, one scoped thread per chunk. Each dot product is a sequential `f32` sum over `k` (`Iterator::sum`), so results are deterministic and independent of the thread count.
* The work is done into a transposed `[n, m]` buffer and copied into `[m, n]` at the end (one extra `m * n` allocation).

```rust
// x [2,3], w [2,3] -> y [2,2]   (from tests/ops.rs)
let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
let w = [1.0, 0.0, -1.0, 0.5, 0.5, 0.5];
assert_eq!(bellows_core::ops::matmul_t(&x, &w, 2, 2, 3), vec![-2.0, 3.0, -2.0, 7.5]);
```

## `rmsnorm`

```rust
pub fn rmsnorm(x: &[f32], w: &[f32], dim: usize, eps: f32) -> Vec<f32>
```

"RMS norm of each `dim`-sized row, scaled by `w`." For each row: `out = v / sqrt(mean(v²) + eps) * w`, with the mean over `dim`. Panics: `assert_eq!(w.len(), dim)`, and `dim > 0` with `x` whole rows (`rmsnorm: N values are not rows of DIM`). The weight is used as is (no `1 + w` variant; callers that need the offset add it to `w` first: bellows-model's reference model does so for `norm_plus_one`, set for Qwen3.5, and the GPU path passes the 1 to its norm kernels).

## `RopeScaling`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    #[default]
    None,
    /// Positions divided by `factor`.
    Linear { factor: f64 },
    /// YaRN: frequencies between `beta_fast` and `beta_slow` rotations over the original context
    /// blend from extrapolated to interpolated; cos/sin are scaled by `attention_factor`.
    Yarn { factor: f64, original_max: f64, beta_fast: f64, beta_slow: f64, attention_factor: f64, truncate: bool },
    /// Llama 3.1: long wavelengths divided by `factor`, a smooth blend between the two bands.
    Llama3 { factor: f64, low_freq_factor: f64, high_freq_factor: f64, original_max: f64 },
}
```

"`rope_scaling` of `config.json`, as HF transformers computes it." The crate does not parse `config.json`; the caller fills the fields (`original_max` is `original_max_position_embeddings`; `truncate` is YaRN's `truncate`, true by default in HF). `PartialEq` only (the fields are `f64`), no `Eq`/`Hash`.

### `RopeScaling::yarn_attention_factor`

```rust
pub fn yarn_attention_factor(factor: f64, mscale: Option<f64>, mscale_all_dim: Option<f64>) -> f64
```

"YaRN's default attention factor for `factor` (HF `get_mscale`), optionally the DeepSeek ratio of two mscales." With `get(m) = if factor <= 1.0 { 1.0 } else { 0.1 * m * ln(factor) + 1.0 }`:

* both `mscale` and `mscale_all_dim` given and non-zero: `get(mscale) / get(mscale_all_dim)`;
* otherwise: `get(1.0)`.

Examples (run): factor 4 → `1.138629436111989`; factor 40 with `Some(1.0), Some(1.0)` → `1.0`; factor 40 with `Some(1.0), Some(0.0)` → `get(1.0)` = `1.3688879454113936`.

### `RopeScaling::inv_freq`

```rust
pub fn inv_freq(self, dim: usize, theta: f64) -> (Vec<f64>, f64)
```

"Inverse frequencies for a head of `dim`, and the factor on cos/sin." Returns `dim / 2` inverse frequencies and the cos/sin multiplier.

* Base frequencies: `1 / theta^(2i / dim)` for `i in 0..dim/2`, rounded through `f32` ("HF computes inv_freq in f32; match that"), then stored as `f64`.
* `None`: base, factor `1.0`.
* `Linear { factor }`: base / `factor`, factor `1.0`.
* `Yarn { .. }`: correction range `corr(rot) = dim · ln(original_max / (rot · 2π)) / (2 · ln theta)`; `low = corr(beta_fast)`, `high = corr(beta_slow)`, floored/ceiled when `truncate`; then `low = max(low, 0)`, `high = min(high, dim - 1)`, and `high += 0.001` if they are equal. For each `i`: `ramp = clamp((i - low) / (high - low), 0, 1)`, frequency `= interpolated · ramp + extrapolated · (1 - ramp)` with `extrapolated = 1 / theta^(2i/dim)` and `interpolated = extrapolated / factor` (computed in `f64`, rounded through `f32`). Factor: `attention_factor`.
* `Llama3 { .. }`: per base frequency `f` with wavelength `2π / f`: shorter than `original_max / high_freq_factor` → `f`; longer than `original_max / low_freq_factor` → `f / factor`; otherwise `smooth = (original_max / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)` and `(1 - smooth) · f / factor + smooth · f`. Factor `1.0`.

Checked against HF transformers' `modeling_rope_utils` (float32) for dim 128, theta 1e6, YaRN factor 4 over 32768 positions and Llama 3.1 factor 8 (`rope_scaling_matches_hf` test, relative tolerance 1e-5). An odd `dim` drops its last dimension (`dim / 2` frequencies).

## `rope_table`

```rust
pub fn rope_table(positions: usize, dim: usize, theta: f64) -> Vec<f32>
```

"cos/sin table for rotary embeddings: `[positions][dim/2][cos, sin]`, computed in f64." Same as `rope_table_scaled(positions, dim, theta, RopeScaling::None)`. Length `positions * (dim / 2) * 2`.

## `rope_table_scaled`

```rust
pub fn rope_table_scaled(positions: usize, dim: usize, theta: f64, scaling: RopeScaling) -> Vec<f32>
```

`rope_table` with `rope_scaling`. Entry `(pos, i)` holds `cos(pos · inv_freq[i]) · factor` and `sin(pos · inv_freq[i]) · factor`, computed in `f64` and rounded to `f32`, where `(inv_freq, factor) = scaling.inv_freq(dim, theta)`.

## `rope`

```rust
pub fn rope(x: &mut [f32], positions: &[u32], heads: usize, dim: usize, table: &[f32])
```

"Rotate-half rotary embedding in place on `x [rows, heads, dim]`." `rows = positions.len()`; row `r` uses `positions[r]`. For each head and `i < dim/2`: `(x0, x1) = (x[i], x[i + dim/2])`, `x[i] = x0·c − x1·s`, `x[i + dim/2] = x1·c + x0·s`. Panics unless `x.len() == positions.len() * heads * dim` (`rope: x is not [rows, heads, dim]`), and on an index error when a position is not in `table`. With an odd `dim` the last element of each head is left alone.

## `attention`

```rust
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    hq: usize,
    hkv: usize,
    dim: usize,
    pos0: usize,
    scale: f32,
) -> Vec<f32>
```

"Causal grouped-query attention. `q [rows, hq, dim]`, `k`/`v [positions, hkv, dim]`; query row `r` is at position `pos0 + r` and sees keys `0..=pos0 + r`." Result `[rows, hq, dim]`.

* Query head `h` reads KV head `h / (hq / hkv)`. Panics (for `attention` and `attention_bidirectional` alike) unless `hkv > 0` and `hq` is a multiple of `hkv` (`attention: HQ query heads are not groups of HKV KV heads`), `q.len() == rows * hq * dim`, `k.len() == v.len()`, and `k` is whole `[positions, hkv, dim]` rows.
* Scores are `q · k * scale` summed in `f32`, then `softmax` (max-subtracted), then the weighted sum of `v`.
* `k` and `v` must hold at least `pos0 + rows` positions; otherwise an index panic.
* No sliding window, sinks, soft-capping or ALiBi.

## `attention_bidirectional`

```rust
#[allow(clippy::too_many_arguments)]
pub fn attention_bidirectional(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    hq: usize,
    hkv: usize,
    dim: usize,
    keys: usize,
    scale: f32,
) -> Vec<f32>
```

"Attention without a mask (encoders): every query row sees all `keys` keys." Same layouts and rules as `attention`; there is no padding mask, so pass only the real keys.

## `softmax`

```rust
pub fn softmax(x: &[f32]) -> Vec<f32>
```

`exp(x - max) / sum`. An empty slice gives an empty vector. If every value is `-inf` (or any is NaN) the result is NaN throughout (`[-inf, -inf]` → `[NaN, NaN]`).

## `silu`

```rust
pub fn silu(x: f32) -> f32
```

`x / (1 + exp(-x))`.

## `silu_mul`

```rust
pub fn silu_mul(gu: &[f32], inter: usize) -> Vec<f32>
```

"`silu(gu[:, :inter]) * gu[:, inter:]` for each row of the fused gate|up output." `gu` is `[rows, 2 * inter]`; the result is `[rows, inter]`. A trailing partial row (when `gu.len()` is not a multiple of `2 * inter`) panics with an index error; `inter == 0` panics inside `chunks`.

## `add_in_place`

```rust
pub fn add_in_place(acc: &mut [f32], x: &[f32])
```

`acc[i] += x[i]` over the shorter of the two slices (`zip`); the extra elements of the longer one are ignored, no panic.

## `argmax`

```rust
pub fn argmax(x: &[f32]) -> usize
```

"Index of the largest value (first one on ties)." NaN values are passed over wherever they are. An empty slice, or one of only NaN, returns `0` (not a panic, not an `Option`).

## `l2_normalize`

```rust
pub fn l2_normalize(x: &mut [f32])
```

"Scales `x` to unit L2 length (zero stays zero)." The norm is an `f32` sum of squares, so very large values can overflow to infinity and give zeros.

## `cosine`

```rust
pub fn cosine(a: &[f32], b: &[f32]) -> f32
```

`a · b / (|a| · |b|)`. Panics unless both have the same length (`cosine: vectors of different lengths`). A zero vector gives NaN.

## `max_abs_diff`

```rust
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32
```

"Largest absolute difference, for comparing kernel outputs with the reference." Panics: `assert_eq!(a.len(), b.len())`. Empty slices give `0.0`. A NaN on one side only counts as an infinite difference, so a kernel that writes NaN never passes a tolerance check; NaN on both sides at the same index, and equal infinities, count as `0.0`.

## `layernorm`

```rust
pub fn layernorm(x: &[f32], w: &[f32], b: &[f32], dim: usize, eps: f32) -> Vec<f32>
```

"Layer norm of rows of `dim`: `(x - mean) / sqrt(var + eps) * w + b`." Population variance (divided by `dim`). Panics unless `w` and `b` have `dim` values (`layernorm: weight and bias must have DIM values`) and `x` is whole rows of `dim > 0`.

## `gelu`

```rust
pub fn gelu(x: f32) -> f32
```

"Exact GELU, `x * Φ(x)` (torch's default `gelu`)." Computed in `f64` as `0.5 · x · (1 + erf(x / √2))` with this module's `erf`. `gelu(1.0)` = `0.8413447`.

## `gelu_tanh`

```rust
pub fn gelu_tanh(x: f32) -> f32
```

"The tanh approximation of GELU (torch's `gelu(approximate="tanh")`)." `0.5 · x · (1 + tanh(0.7978845608028654 · (x + 0.044715 · x³)))` in `f64`. `gelu_tanh(1.0)` = `0.841192`.

## `erf`

```rust
pub fn erf(x: f64) -> f64
```

"The error function (Numerical Recipes' Chebyshev `erfc`, relative error below 1.2e-7)." `erf(x) = 1 − erfc(|x|)` for `x ≥ 0`, `erfc(|x|) − 1` otherwise. `erf(1.0)` = `0.8427007877600067` (the exact value is 0.8427007929...).
