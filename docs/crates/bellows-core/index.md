---
title: bellows-core
parent: Crates
nav_order: 2
has_children: true
permalink: /crates/bellows-core/
---

`bellows-core` (crate `bellows_core`) holds the element types of checkpoints, the conversions between them and `f32`, little-endian byte helpers, and the CPU reference ops: plain, single-purpose Rust versions of what the GPU kernels compute. Every kernel in [bellows-kernels](../bellows-kernels/index.md) is tested against these ops, and [bellows-model](../bellows-model/index.md) runs whole models with them to check the GPU forward pass layer by layer. It is the bottom of the workspace: no other bellows crate is below it, and it has no dependencies.

* Version: `0.2.0`. Edition 2024. MSRV (`rust-version`) 1.90. License MIT. Edition, MSRV and license from the workspace `Cargo.toml`; the version is the crate's own (unchanged since 0.2.0, which `anvil release` does not re-publish).
* No features. No dependencies, no dev-dependencies.
* Lints: the workspace's list, copied into its own `Cargo.toml` with one change: `unsafe_code = "deny"` instead of `"forbid"` (forbid cannot be lifted for one item), plus `unsafe_op_in_unsafe_fn = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"`. The crate has exactly one `unsafe` block, in `cpu_bf16::call`, which enters the AVX-512 BF16 kernels after checking that the CPU has them; see [The one `unsafe` call](api-cpu.md#the-one-unsafe-call).
* Everything is `f32` (row-major slices) except where noted: rotary tables and the YaRN/Llama 3 frequency formulas are computed in `f64`, exact GELU in `f64`.
* The ops are written for clarity, not speed. Only `matmul_t` uses threads (`std::thread::scope`, one chunk of output columns per thread).

## Install

```toml
[dependencies]
bellows-core = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
```

## Dependencies

None. The crate uses only `std` (`std::thread` for `matmul_t`). This follows the workspace policy: bellows crates depend on `std` and quench crates only (plus `tokio` in the server).

## Modules

| Module | What |
|---|---|
| crate root | `f32_bytes`, `bytes_f32`, `u32_bytes`, and re-exports of `DType` and the six scalar conversions |
| `dtype` | `DType`, bf16/f16/float8 e4m3 conversions, `to_f32` for raw tensor bytes |
| `ops` | CPU reference ops: matmul, RMS norm, layer norm, rotary embeddings with `RopeScaling`, causal and bidirectional attention, softmax, SiLU, GELU, `erf`, and comparison helpers |

## Where to go next

* [Usage](usage.md): worked examples.
* [API reference: crate root and `dtype`](api.md)
* [API reference: `ops`](api-ops.md)
* [Internals](internals.md): number formats bit by bit, rounding, data layouts, numerical limits.
* [Testing](testing.md)
* The crate that is tested against these ops: [bellows-kernels](../bellows-kernels/index.md). The crate overview: [Crates](../index.md).

## Minimal example

```rust
use bellows_core::{DType, dtype::to_f32, ops};

// Two bf16 values as they sit in a safetensors file: 1.0 and -2.0.
let raw = [0x80u8, 0x3f, 0x00, 0xc0];
let x = to_f32(DType::from_safetensors("BF16").unwrap(), &raw).unwrap();
assert_eq!(x, vec![1.0, -2.0]);

// y = x · wᵀ with w in the HF Linear layout [out, in] = [1, 2].
let y = ops::matmul_t(&x, &[0.5, 0.25], 1, 1, 2);
assert_eq!(y, vec![0.0]);
```
