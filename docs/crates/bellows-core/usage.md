---
title: Usage
parent: bellows-core
grand_parent: Crates
nav_order: 1
---

Worked examples, from reading checkpoint bytes to checking a GPU kernel. The values shown were produced by running the snippets against the crate.

## 1. Read raw tensor bytes as f32

Goal: turn the bytes of a safetensors tensor into `f32` values.

```rust
use bellows_core::{DType, dtype::to_f32};

let dtype = DType::from_safetensors("BF16").expect("a known dtype");   // None for unknown names
let raw = [0x80u8, 0x3f, 0x00, 0xc0];
assert_eq!(dtype.size(), 2);                                            // bytes per element
assert_eq!(to_f32(dtype, &raw), Some(vec![1.0, -2.0]));
assert_eq!(to_f32(DType::I32, &raw), None);                             // integer types: None
```

Pitfalls:

* `to_f32` is only for `F32`, `F16`, `BF16` and `F8E4M3`. Integer dtypes return `None`.
* A trailing partial element is dropped without an error: three bytes of `BF16` give one value. Check `bytes.len() % dtype.size() == 0` yourself if a short tensor must be an error.
* The safetensors names are case-sensitive and must be spelled as safetensors writes them (`"F8_E4M3"`, not `"F8E4M3"`).
* `to_f32` lives in `bellows_core::dtype`; it is not re-exported at the crate root.

## 2. Convert scalars between formats

Goal: write values as bf16, f16 or float8 e4m3 and read them back.

```rust
use bellows_core::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_f8e4m3, f8e4m3_to_f32};

assert_eq!(f32_to_bf16(3.14159), 0x4049);
assert_eq!(bf16_to_f32(0x4049), 3.140625);

assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);  // a tie rounds to even
assert_eq!(f32_to_f16(1e6), 0x7c00);                 // overflow is +infinity
assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));    // smallest subnormal

assert_eq!(f32_to_f8e4m3(1000.0), 0x7e);             // saturates at 448
assert_eq!(f32_to_f8e4m3(f32::INFINITY), 0x7e);      // infinity saturates too
assert!(f8e4m3_to_f32(0x7f).is_nan());               // e4m3 "fn": 0x7f/0xff are NaN
```

Pitfalls:

* f16 overflow becomes infinity; e4m3 overflow saturates to ±448 (`0x7e`/`0xfe`). They differ on purpose: f16 matches GLSL `packHalf2x16` on RADV, e4m3 has no infinity.
* `f32_to_f8e4m3` maps `-0.0` to `0x80` and NaN to `0x7f` (positive NaN, whatever the input sign).

## 3. Move f32 and u32 data to and from bytes

Goal: build the byte payloads that GPU buffers and push constants take.

```rust
use bellows_core::{bytes_f32, f32_bytes, u32_bytes};

let bytes = f32_bytes(&[1.5, -0.0]);
assert_eq!(bytes_f32(&bytes), vec![1.5, -0.0]);
assert_eq!(bytes_f32(&[0, 0, 128, 63, 1]), vec![1.0]);    // trailing byte ignored
assert_eq!(u32_bytes(&[3, 1000]), vec![3, 0, 0, 0, 232, 3, 0, 0]);
```

All three are little-endian regardless of the host. `u32_bytes` is how the kernels' push constants are written (see [bellows-vk usage](../bellows-vk/usage.md)).

## 4. A linear layer and a norm

Goal: compute `y = rmsnorm(x) · wᵀ` on the CPU.

```rust
use bellows_core::ops;

let (m, k, n) = (2, 3, 2);
let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];          // [m, k]
let g = [1.0, 1.0, 1.0];                         // norm weight [k]
let w = [1.0, 0.0, -1.0, 0.5, 0.5, 0.5];         // [n, k], the HF Linear layout
let h = ops::rmsnorm(&x, &g, k, 1e-6);
let y = ops::matmul_t(&h, &w, m, n, k);          // [m, n]
assert_eq!(y.len(), m * n);
```

Pitfalls:

* `matmul_t` takes `w` as `[out, in]` (what HF checkpoints store), not `[in, out]`. It asserts `x.len() == m * k` and `w.len() == n * k`.
* `rmsnorm` and `layernorm` panic when `x` is not whole rows of `dim` (and `layernorm` when `w` or `b` is not `dim` long): shape mistakes show up at once instead of as a quietly wrong last row.
* With `eps = 0.0` an all-zero row gives NaN (`0 * inf`).

## 5. Rotary embeddings with `rope_scaling`

Goal: apply rotary position embeddings to a query of shape `[rows, heads, dim]`, with the YaRN scaling of a model's `config.json`.

```rust
use bellows_core::ops::{self, RopeScaling};

let factor = 4.0;
let scaling = RopeScaling::Yarn {
    factor,
    original_max: 32768.0,
    beta_fast: 32.0,
    beta_slow: 1.0,
    attention_factor: RopeScaling::yarn_attention_factor(factor, None, None),
    truncate: true,
};
let (positions, dim, heads) = (8, 128, 2);
let table = ops::rope_table_scaled(positions, dim, 1e6, scaling);   // [positions][dim/2][cos, sin]
assert_eq!(table.len(), positions * dim);
assert!((table[0] - 1.138_629_4).abs() < 1e-6);                     // cos(0) · attention factor

let mut q = vec![0.5f32; 1 * heads * dim];
ops::rope(&mut q, &[3], heads, dim, &table);                        // one row at position 3
```

Pitfalls:

* The table must cover every position you pass to `rope`; an out-of-range position panics with an index error.
* `rope` is the rotate-half (NeoX/HF Llama) form: element `i` pairs with `i + dim/2`, not with `i + 1`.
* YaRN scales cos and sin by `attention_factor`, so the table entries are not unit length.
* `RopeScaling::Linear` divides the inverse frequencies by `factor` (equivalent to dividing positions).

## 6. Grouped-query attention

Goal: the reference result for a causal attention kernel with 4 query heads sharing 2 KV heads.

```rust
use bellows_core::ops;

let (rows, hq, hkv, dim) = (2usize, 4usize, 2usize, 8usize);
let q: Vec<f32> = (0..rows * hq * dim).map(|i| (i as f32 * 0.37).sin()).collect();
let k: Vec<f32> = (0..rows * hkv * dim).map(|i| (i as f32 * 0.11).cos()).collect();
let v: Vec<f32> = (0..rows * hkv * dim).map(|i| i as f32).collect();
let scale = 1.0 / (dim as f32).sqrt();

// Causal: query row r is at position pos0 + r and sees keys 0..=pos0 + r.
let out = ops::attention(&q, &k, &v, rows, hq, hkv, dim, 0, scale);
assert_eq!(out.len(), rows * hq * dim);
assert_eq!(&out[..2], &[0.0, 1.0]);   // row 0 sees only key 0, so it returns v[0]

// Encoder: every row sees all `keys` keys.
let enc = ops::attention_bidirectional(&q, &k, &v, rows, hq, hkv, dim, 2, scale);
assert_eq!(enc.len(), rows * hq * dim);
```

Pitfalls:

* `k` and `v` must hold at least `pos0 + rows` positions (causal) or `keys` positions (bidirectional); fewer panics on a slice index.
* `hq` must be a multiple of `hkv`. The head mapping is `kv_head = h / (hq / hkv)`; other ratios read the wrong KV head or panic, and `hkv == 0` divides by zero.

## 7. Check a GPU kernel against the reference

Goal: the pattern every kernel test in bellows-kernels follows.

```rust
use bellows_core::ops;

fn check(gpu_out: &[f32], gu: &[f32], inter: usize) {
    let want = ops::silu_mul(gu, inter);
    let diff = ops::max_abs_diff(gpu_out, &want);   // asserts equal lengths
    assert!(diff < 1e-5, "max abs diff {diff}");
}
```

For embeddings and normalised vectors use `ops::cosine` and `ops::l2_normalize`. `cosine` of a zero vector is NaN; `l2_normalize` leaves a zero vector at zero. A full GPU-side example (the `silu_mul` kernel run through [bellows-vk](../bellows-vk/usage.md) and compared with `ops::silu_mul`) gave a maximum difference of `1.19e-7` on the 7900 XTX.

## 8. Activations and the error function

```rust
use bellows_core::ops;

assert!((ops::silu(1.0) - 0.731_058_6).abs() < 1e-6);
assert!((ops::gelu(1.0) - 0.841_344_7).abs() < 1e-6);        // exact: x · Φ(x)
assert!((ops::gelu_tanh(1.0) - 0.841_192).abs() < 1e-6);     // tanh approximation
assert!((ops::erf(1.0) - 0.842_700_79).abs() < 1.2e-7);
assert_eq!(ops::layernorm(&[1.0, 3.0], &[1.0, 1.0], &[0.0, 0.5], 2, 0.0), vec![-1.0, 1.5]);
```

`gelu` and `erf` compute in `f64`; `erf` uses the Numerical Recipes Chebyshev `erfc` fit (relative error below 1.2e-7), so `gelu` is not bit-exact with torch.
