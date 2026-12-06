---
title: API reference
parent: bellows-kernels
grand_parent: Crates
nav_order: 2
---

Everything public is at the crate root, plus one public module, `gguf_tables`. The launchers are methods of one type, [`Kernels`](#kernels); they are documented by area on three pages:

* [Matmul and weights](api-matmul.md): `WeightFormat`, `WeightRef`, `MatmulKind`, `GGUF_TYPES`, `gguf_tables`, `matmul`, `matmul_with`, `matmul_strided`, `has_coop`, the float8 path (`has_fp8_act`, `fp8_act_rows`, `quant_fp8`, `matmul_fp8_act`, `set_fp8_act_scratch`), `prepare_gguf`, `gguf_int8_activations`.
* [Attention](api-attention.md): `AttentionShape`, `KvFormat`, `QkvLayout`, `FLASH_MIN_ROWS`, `attention_plan`, `attention_scratch_bytes`, `rope`, `qkv_rope_store`, `qkv_rope_store_with`, `kv_store`, `paged_attention`, `flash_block_rows`, `flash_attention`, `flash_attention_bidirectional`.
* [Layers](api-layers.md): `embed`, `embed_add`, `rmsnorm`, `rmsnorm_offset`, `layernorm`, `gelu`, `gelu_tanh`, `tanh`, `silu_mul`, `gate_mul`, `row_gate_mul`, `gather_rows`, `argmax`, `conv1d`, `conv_state`, `gated_delta`, `CONV_KERNEL`, `SEQ_RUN`, `NO_SNAPSHOT`, `DELTA_HEAD_DIM`, `DELTA_SPLIT`, `DeltaShape`, `moe_route`, `moe_matmul`, `moe_combine`, `MoeShape`, `MOE_MAX_EXPERTS`, `MOE_MAX_TOP_K`.

Types used in every signature come from [bellows-vk](../bellows-vk/index.md): `Context`, `Recorder<'a>`, `BufferSlice<'a>`, `Error`, `Result<T> = std::result::Result<T, Error>`. Every launcher error raised by this crate is `Error::Usage(String)`; errors from `Context::kernel`, `Recorder::dispatch` and `Recorder::fill` pass through unchanged.

No item is `unsafe`, feature-gated or `#[must_use]`. `Kernels` is `Send + Sync` (its fields are `bellows-vk` handles, which are), not `Clone`.

## All public items, in source order

| Item | Kind | Page |
|---|---|---|
| `SPIRV` | const | [below](#spirv) |
| `WeightFormat` | enum | [matmul](api-matmul.md#weightformat) |
| `gguf_tables` (`IQ2XXS_GRID`, `IQ3XXS_GRID`, `IQ4NL_VALUES`) | module, 3 consts | [matmul](api-matmul.md#module-gguf_tables) |
| `GGUF_TYPES` | const | [matmul](api-matmul.md#gguf_types) |
| `WeightRef<'a>` (+ `From<BufferSlice<'a>>`) | struct | [matmul](api-matmul.md#weightref) |
| `MatmulKind` | enum | [matmul](api-matmul.md#matmulkind) |
| `Kernels` | struct, 37 methods | [below](#kernels) and the three area pages |
| `MOE_MAX_EXPERTS`, `MOE_MAX_TOP_K` | consts | [layers](api-layers.md#moe_max_experts-moe_max_top_k) |
| `MoeShape` | struct | [layers](api-layers.md#moeshape) |
| `CONV_KERNEL`, `DELTA_HEAD_DIM`, `DELTA_SPLIT` | consts | [layers](api-layers.md#conv_kernel-delta_head_dim-delta_split) |
| `DeltaShape` | struct | [layers](api-layers.md#deltashape) |
| `QkvLayout` | struct | [attention](api-attention.md#qkvlayout) |
| `AttentionShape` | struct | [attention](api-attention.md#attentionshape) |
| `KvFormat` (+ `bytes`) | enum | [attention](api-attention.md#kvformat) |
| `FLASH_MIN_ROWS` | const | [attention](api-attention.md#flash_min_rows) |
| `attention_plan` | fn | [attention](api-attention.md#attention_plan) |
| `attention_scratch_bytes` | fn | [attention](api-attention.md#attention_scratch_bytes) |

Private, though sometimes mentioned in comments: `CoopShape` (the GEMM build shapes `Strip`/`Stack`/`Block`), `Coop`, `Flash`, `GgufKernels`, `gguf_layout` (the `(weights per block, slot bytes)` lookup behind `GGUF_TYPES`), `gguf_table_words`, `Q8Kernels` (the int8-activation builds and scratch), `Q8_MAX_ELEMS` (64 x 32768), `Push`, `need`, `fits`, `spread`, and the constants `MATMUL_ROWS` (8), `MATMUL_COLS` (4), `MATVEC_COLS` (4), `MATVEC_ROWS` (`[1, 2, 3, 4, 5, 6, 8]`), `matvec_cpt` (output columns per thread group of a build), `COOP_BK` (32), `COOP_THREADS` (256), `FP8_ACT_ROWS` (256), `FP8_ACT_GROUP` (8), `MATMUL_PUSH` (36), `MOE_ROWS` (`[1, 2, 4, 8]`), `MOE_GEMM_PAIRS_PER_EXPERT` (6), `moe_tile_grid` (the matvec variant, `NR`, tile bound and grid for a batch), `ATTENTION_GROUP` (8), `ATTENTION_TARGET_WORKGROUPS` (256), `ATTENTION_MAX_SPLITS` (256), `ATTENTION_MIN_CHUNK` (32). Their roles are on the [Internals](internals.md) page.

## `SPIRV`

```rust
pub const SPIRV: &[(&str, &[u8])];
```

The name and embedded SPIR-V bytes of every compiled shader: 45 entries, one per `glsl/<name>.comp`, the bytes being `include_bytes!("../spv/<name>.spv")`. Names: `embed`, `rmsnorm`, `matmul_bf16`, `matvec_bf16`, `matvec_fp8`, `matmul_coop_fp8`, `matvec_int4`, `matmul_coop_int4`, `matmul_coop`, `attention_combine`, `flash_attention`, `qkv_rope_store`, `paged_attention_fp8`, `flash_attention_fp8`, `qkv_rope_store_fp8`, `rope`, `paged_attention`, `kv_store`, `gather_rows`, `argmax`, `layernorm`, `gelu`, `conv1d`, `conv_state`, `gated_delta`, `gate_mul`, `quant_fp8`, `matmul_coop_f8`, `moe_matvec_bf16`, `moe_matvec_fp8`, `moe_matvec_int4`, `moe_route`, `zero_u32`, `moe_tiles`, `moe_combine`, `matvec_gguf`, `matmul_coop_gguf`, `moe_matvec_gguf`, `moe_coop_bf16`, `moe_coop_fp8`, `moe_coop_int4`, `moe_coop_gguf`, `matvec_gguf_q8`, `quant_q8`, `silu_mul`.

Its doc comment says it exists "for the freshness test": `spv_matches_sources` recompiles each `<name>.comp` and compares the bytes (see [Testing](testing.md)). It is not needed to use the launchers.

## `Kernels`

```rust
#[derive(Debug)]
pub struct Kernels { /* private */ }
```

All pipelines of one `Context`, built once. Holds a clone of the `Context`.

### `Kernels::new`

```rust
pub fn new(ctx: &Context) -> Result<Self>
```

Builds every non-GGUF pipeline with `Context::kernel` (name, SPIR-V, binding count, push-constant bytes, specialization constants):

* fixed kernels: `embed`, `rmsnorm`, `matmul_bf16`, `rope`, `attention_combine`, `kv_store`, `gather_rows`, `argmax`, `silu_mul`, `layernorm`, `gelu`, `conv1d` and `conv_state` (spec `[CONV_KERNEL]`), `gated_delta` (spec `[DELTA_HEAD_DIM, DELTA_SPLIT]`), `gate_mul`, `moe_route`, `moe_combine`, `qkv_rope_store` and `qkv_rope_store_fp8`;
* matvec per weight format (bf16, fp8, int4) and per row count `NR` in `[1, 2, 3, 4, 5, 6, 8]`: 21 pipelines named `matvec_<fmt>x<NR>` (spec `[NR, 0, 1]`);
* MoE matvec per format and per `NR` in `[1, 2, 4, 8]`: 12 pipelines `moe_matvec_<fmt>x<NR>`; `zero_u32` and `moe_tiles` (the routing's clear and tile table);
* paged attention per KV format and keys-per-step `KPI` in `[1, 2, 4]`: 6 pipelines (`paged_attention`, `paged_attention_k2`, `paged_attention_k4`, and the `_fp8` ones);
* only when `ctx.info().float16` and `ctx.info().coop_f16` contains `[16, 16, 16]`: the cooperative-matrix GEMM per format in three shapes (`matmul_coop_<fmt>_strip`, `_stack`, `_block`), and the mixture-of-experts GEMM per format in the block shape (`moe_coop_<fmt>`, 7 bindings, 44 push bytes); otherwise `has_coop()` is `false`;
* only when `ctx.info().coop_fp8` contains `[16, 16, 16]` (e4m3 cooperative matrices, RDNA4): the float8 GEMM in two shapes (`matmul_coop_f8_stack`, `matmul_coop_f8_block`) and `quant_fp8`; otherwise `has_fp8_act()` is `false` (see [the float8 path](api-matmul.md#the-float8-path-fp8-weights-on-rdna4));
* prefill attention ([`Flash`](internals.md#prefill-attention-builds)): per KV format and head size 64/128/256, only with fp16 cooperative matrices 16x16x16, `subgroup_size >= 16`, and enough shared memory; the f16 KV format also gets the non-causal (`_bidi_`) builds.

GGUF pipelines are not built here; see [`prepare_gguf`](api-matmul.md#kernelsprepare_gguf).

Errors: `<device>: subgroups of N lanes are not supported (bellows' kernels need 32 or 64)` for other subgroup sizes (see [Internals](internals.md#what-the-launchers-check)); otherwise whatever `Context::kernel` returns (for example a pipeline the driver refuses). Building takes the driver's pipeline-compilation time for about 40-60 pipelines; do it once per context.

### Launchers

Each launcher has the shape

```rust
pub fn <name><'a>(&'a self, rec: &mut Recorder<'a>, /* buffers, sizes */) -> Result<()>
```

The `'a` ties the kernels and every buffer to the recorder, so neither can be dropped before the recording is submitted. See the area pages for each one.
