---
title: bellows-kernels
parent: Crates
nav_order: 5
has_children: true
permalink: /crates/bellows-kernels/
---

`bellows-kernels` (crate `bellows_kernels`) holds every GPU compute kernel of Bellows as GLSL source, the SPIR-V compiled from it, and one typed launcher per kernel. A launcher checks sizes, packs the push constants and records one dispatch (two for split attention) into a [bellows-vk](../bellows-vk/index.md) `Recorder`. The model code in [bellows-model](../bellows-model/index.md) calls these launchers; it never touches a shader directly. The crate replaces the ROCm/HIP kernels of vLLM and llama.cpp for the paths Bellows runs.

* Version: `0.1.0`. Edition 2024. `rust-version = "1.90"`. License MIT. No features.
* Workspace lints: `unsafe_code = "forbid"` (no `unsafe` in this crate; all FFI is in `bellows-vk`), `missing_debug_implementations = "deny"`.
* 34 shaders (`glsl/*.comp`, sharing `glsl/*.glsl` includes), compiled ahead of time into `spv/*.spv` and embedded with `include_bytes!`. Building the crate needs no shader compiler.
* Activations and outputs are f32. Weights: bf16, float8 e4m3 with f32 block scales, unsigned 4-bit with per-group scale/zero, and 12 llama.cpp GGUF block types. KV cache: f16 or float8 e4m3.
* Matmul kernels: a matrix-vector kernel for few rows (decode) and a cooperative-matrix (`VK_KHR_cooperative_matrix`, f16 in, f32 accumulate) GEMM for prefill; the launcher picks one from the shape (see [Internals](internals.md#matmul-kernel-selection)).
* Attention: paged decode attention with key splits (flash decoding), cooperative-matrix prefill attention ("flash attention"), both over a paged KV cache with block tables.
* Linear attention (Qwen3.5 gated DeltaNet), short causal convolution, mixture-of-experts routing/matmul/combine.

## Install

```toml
[dependencies]
bellows-kernels = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
bellows-vk = { version = "0.1", registry = "ennor" }        # Context, Buffer, Recorder are in the launchers' signatures
```

## Dependencies

| Crate | Kind | Why |
|---|---|---|
| [bellows-vk](../bellows-vk/index.md) | normal | `Context`, `Kernel`, `Recorder`, `BufferSlice`, `Buffer`, `Error`, `Result`: pipeline creation and dispatch recording |
| [bellows-core](../bellows-core/index.md) | **dev only** | CPU reference ops (`ops::matmul_t`, `ops::rope_table`, ...) and dtype conversions for the tests and the `attention_bench` example |

`bellows-core` is not a normal dependency: the rotary table the `rope` and `qkv_rope_store` launchers read is built by the caller (normally with `bellows_core::ops::rope_table`), not by this crate.

No third-party crates. The shader toolchain (`glslc` from shaderc, `spirv-val` from SPIRV-Tools) is needed only by `scripts/shaders.sh` and by the `spv_matches_sources` test (see [Internals](internals.md#spir-v-build)).

## Where to go next

* [Usage](usage.md): worked examples, from one matmul to a paged-attention decode step.
* [API reference](api.md): every public item; launchers by area in [matmul and weights](api-matmul.md), [attention](api-attention.md), [layers](api-layers.md).
* [Internals](internals.md): SPIR-V build, push constants, kernel selection, attention planning, validation rules.
* [Shaders](shaders.md): one entry per shader: what it computes, buffers, workgroup and grid, specialization constants.
* [Weight formats](weight-formats.md): byte layouts of bf16, fp8, int4 and every GGUF block type, the i-quant tables buffer.
* [Testing](testing.md)

## Minimal example

```rust
use bellows_kernels::Kernels;
use bellows_vk::{Context, MemoryKind};

let ctx = Context::new(None)?;                   // first discrete GPU (or BELLOWS_DEVICE)
let kernels = Kernels::new(&ctx)?;               // builds every pipeline once
let (m, n, k) = (1u32, 4u32, 8u32);
let x: Vec<u8> = (0..m * k).flat_map(|i| (i as f32).to_le_bytes()).collect();
// bf16 weights [n, k], two per u32 (element 2i in the low half): 1.0 is 0x3f80.
let w: Vec<u8> = (0..n * k).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
let bx = ctx.buffer_from(&x)?;
let bw = ctx.buffer_from(&w)?;
let by = ctx.buffer(u64::from(m * n) * 4, MemoryKind::Device)?;
let mut rec = ctx.record()?;
kernels.matmul(&mut rec, bx.all(), bw.all(), by.all(), m, n, k, false)?;   // y = x . W^T
rec.submit()?;
let y = ctx.download(&by, 0, u64::from(m * n) * 4)?;
assert_eq!(f32::from_le_bytes(y[0..4].try_into().unwrap()), 28.0);          // 0 + 1 + ... + 7
# Ok::<(), Box<dyn std::error::Error>>(())
```
