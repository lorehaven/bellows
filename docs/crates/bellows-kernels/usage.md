---
title: Usage
parent: bellows-kernels
grand_parent: Crates
nav_order: 1
---

The examples follow the crate's GPU tests (`tests/kernels.rs`) and the model code in `bellows-model`. They need a Vulkan device; the helpers `f32_bytes`, `u32_bytes`, `f32_to_bf16` are from [bellows-core](../bellows-core/index.md).

General rules for every launcher:

* All launchers take `&self` (except `Kernels::new` and `prepare_gguf`) and a `&mut Recorder<'a>`; they record and return. Nothing runs until `Recorder::submit`.
* `bellows-vk` puts a full compute/transfer memory barrier after every recorded command, so consecutive launches in one recorder see each other's writes in order. No manual barriers are needed.
* Sizes are counts of elements, not bytes. A buffer that is too small is an `Error::Usage("<kernel>: <name> has B bytes, needs N")` before anything is recorded; not every binding is checked (see [Internals](internals.md#what-the-launchers-check)).
* A zero count (rows, `n`, ...) in a grid dimension is refused by `Recorder::dispatch` (`"<kernel>: [x, y, z] workgroups"`), except in `paged_attention` (no listed rows) and `flash_attention*` (`n == 0`), which return `Ok(())` without recording.

## 1. A decode-sized matmul with bias and accumulation

Goal: `y[m, n] = x[m, :] . W[n, :] + bias[n]`, added onto `y`.

```rust
use bellows_core::{f32_bytes, f32_to_bf16};
use bellows_kernels::{Kernels, WeightFormat, WeightRef};
use bellows_vk::Context;

let ctx = Context::new(None)?;
let kernels = Kernels::new(&ctx)?;
let (m, n, k) = (1usize, 37usize, 256usize);
let x = vec![0.5f32; m * k];
let w_bf16: Vec<u8> = vec![0.25f32; n * k].iter().flat_map(|v| f32_to_bf16(*v).to_le_bytes()).collect();
let bias = vec![1.0f32; n];
let bx = ctx.buffer_from(&f32_bytes(&x))?;
let bw = ctx.buffer_from(&w_bf16)?;
let bb = ctx.buffer_from(&f32_bytes(&bias))?;
let by = ctx.buffer_from(&f32_bytes(&vec![2.0; m * n]))?;           // existing values
let w = WeightRef { data: bw.all(), scales: None, format: WeightFormat::Bf16, bias: Some(bb.all()) };
let mut rec = ctx.record()?;
kernels.matmul(&mut rec, bx.all(), w, by.all(), m as u32, n as u32, k as u32, true)?;
rec.submit()?;
// each y = 2 + (256 * 0.5 * 0.25 + 1) = 35
# Ok::<(), Box<dyn std::error::Error>>(())
```

Effect: with `m <= 8` the matvec kernel runs (one weight read shared by all rows). The bias is added once per output, also with `accumulate`. Pitfalls: `k` must be even (and a multiple of 8 for every kernel except the bf16 `Basic` one); a plain `BufferSlice` converts into a bf16 `WeightRef` without bias, so `kernels.matmul(&mut rec, x, w_slice, y, ...)` also works.

## 2. Quantized weights: fp8 block scales and int4 groups

```rust
use bellows_kernels::{WeightFormat, WeightRef};

// fp8 e4m3 [n, k], 4 per u32, with f32 scales [ceil(n / 128), ceil(k / 128)]
let fp8 = WeightRef { data: w8.all(), scales: Some(s8.all()), format: WeightFormat::Fp8 { bn: 128, bk: 128 }, bias: None };
kernels.matmul(&mut rec, x.all(), fp8, y.all(), m, n, k, false)?;

// unsigned int4 [n, k / 8] u32 words, plus one u32 packHalf2x16(scale, zero) per row and group of 128
let int4 = WeightRef { data: w4.all(), scales: Some(sz.all()), format: WeightFormat::Int4 { group: 128 }, bias: None };
kernels.matmul(&mut rec, x.all(), int4, y.all(), m, n, k, false)?;
```

Per-tensor fp8 is `Fp8 { bn: n, bk: k }`, per-channel `Fp8 { bn: 1, bk: k }`. Byte layouts are in [Weight formats](weight-formats.md). Pitfalls: a quantized format without `scales` is `"matmul: quantized weight without scales"`; `bk`/`group` must be positive multiples of 8 and `k` a multiple of 8; the scales buffer must hold `ceil(n / bn) * ceil(k / bk)` words.

### FP8 with quantized activations (RDNA4)

On a device with e4m3 cooperative matrices, per-channel or per-tensor FP8 weights can run on the float8 matrix units. Give `Kernels` room once and `matmul` (Auto) does it from 3 rows on; or quantize and multiply yourself:

```rust
use bellows_kernels::Kernels;

if kernels.has_fp8_act() {
    let rows = u64::from(Kernels::fp8_act_rows(max_rows));        // rounded up to 256
    // Automatic: every eligible matmul quantizes into this scratch first.
    kernels.set_fp8_act_scratch(ctx.buffer(rows * u64::from(max_k), MemoryKind::Device)?, ctx.buffer(rows * 4, MemoryKind::Device)?);

    // Explicit: e4m3 rows + one scale per row, then the float8 GEMM.
    let per_channel = WeightRef { data: w8.all(), scales: Some(s8.all()), format: WeightFormat::Fp8 { bn: 1, bk: k }, bias: None };
    kernels.quant_fp8(&mut rec, x.all(), q.all(), qs.all(), m, k)?;
    kernels.matmul_fp8_act(&mut rec, q.all(), qs.all(), per_channel, y.all(), m, n, k, false)?;
}
```

`set_fp8_act_scratch` takes `&mut self`: call it before sharing the `Kernels`. The results differ from the f16 GEMM by the activations' rounding to e4m3 (a few percent per product on random data); that is the trade vLLM makes for FP8-dynamic checkpoints.

## 3. GGUF block weights

GGUF kernels are built on request, per ggml type, because a model uses only a few types.

```rust
use bellows_kernels::{Kernels, WeightFormat, WeightRef, GGUF_TYPES};

let mut kernels = Kernels::new(&ctx)?;
kernels.prepare_gguf(&[12, 14], false)?;          // Q4_K and Q6_K; `true` also builds the MoE kernels
assert!(GGUF_TYPES.iter().any(|t| t.0 == 12));
// `slots`: the file's blocks copied into 4-byte aligned slots (Q4_K: 144 bytes, unchanged; Q6_K: 210 -> 212)
let w = WeightRef { data: slots.all(), scales: None, format: WeightFormat::Gguf { ty: 12 }, bias: None };
kernels.matmul(&mut rec, x.all(), w, y.all(), m, n, k, false)?;   // k: a multiple of 256 for Q4_K
```

`bellows_model::gguf::GgmlType::to_slots` does the slot copy. Pitfalls: an unprepared type is `"matvec: GGUF type 12 not prepared (Kernels::prepare_gguf)"` (or `matmul_coop:`/`moe_matmul`/`gguf tables:`); a type outside [`GGUF_TYPES`](api-matmul.md#gguf_types) is `"GGUF type T has no kernel"`; the `scales` field is ignored for GGUF (the launcher binds its own i-quant tables buffer there).

## 4. Writing into columns of a wider output

A fused projection whose parts are stored in different formats writes each part into its column range with `matmul_strided`:

```rust
// y has rows of 3 * n floats; this part fills columns n .. 2n
let y_part = y.slice(u64::from(n) * 4, y.size() - u64::from(n) * 4)?;
kernels.matmul_strided(&mut rec, x.all(), w_part, y_part, m, n, k, 3 * n, false)?;
```

The `y` slice starts at the first column of the range; rows are `ystride` floats apart. Pitfalls: `ystride >= n`; the bf16 `Basic` kernel (which `Auto` picks when `k` is even but not a multiple of 8) does not take a stride and fails with `"matmul: the basic kernel takes bf16 without bias only"`; the slice offset must meet the device's storage-buffer offset alignment (checked by `Recorder::dispatch`).

## 5. Norms, activations and the SwiGLU step

```rust
// RMS norm with a bf16 weight [dim]; Qwen3.5 uses rmsnorm_offset(..., 1.0) for its `1 + w` weights
kernels.rmsnorm(&mut rec, h.all(), norm_w.all(), xn.all(), rows, dim, 1e-6)?;
// gate|up projection [rows, 2 * inter], then out = silu(gate) * up
kernels.matmul(&mut rec, xn.all(), gate_up, gu.all(), rows, 2 * inter, dim, false)?;
kernels.silu_mul(&mut rec, gu.all(), act.all(), rows, inter)?;
kernels.matmul(&mut rec, act.all(), down, h.all(), rows, dim, inter, true)?;   // residual add
```

`out` may be the same slice as `x` for `rmsnorm` and `layernorm`. `gelu`, `gelu_tanh` and `tanh` work in place on `n` floats.

## 6. One attention step over a paged KV cache

```rust
use bellows_kernels::{attention_scratch_bytes, AttentionShape, KvFormat, QkvLayout};

// qkv [rows, (hq + 2 hkv) * dim] from the fused projection
kernels.qkv_rope_store(&mut rec, qkv.all(), positions.all(), rope_table.all(), slots.all(),
    Some((q_norm.all(), k_norm.all(), 1e-6)), q.all(), k_pool.all(), v_pool.all(),
    rows, hq, hkv, dim, KvFormat::F16)?;
let shape = AttentionShape { rows, hq, hkv, dim, block_size: 16, max_blocks, scale: 1.0 / (dim as f32).sqrt(), max_keys, kv: KvFormat::F16 };
let scratch = ctx.buffer(attention_scratch_bytes(hq, dim), bellows_vk::MemoryKind::Device)?;
kernels.paged_attention(&mut rec, q.all(), k_pool.all(), v_pool.all(), out.all(), info.all(), tables.all(),
    None, Some(scratch.all()), shape)?;
```

* `rope_table` is `bellows_core::ops::rope_table(max_positions, rot, theta)` uploaded as f32: cos/sin pairs, `rot / 2` pairs per position (`rot = dim` here).
* `slots[r]` = `block * block_size + offset` of row `r`'s cache entry; `info [rows, 2]` = (sequence, position); `tables [seqs, max_blocks]` = the block ids of each sequence.
* With `scratch`, long contexts with few rows are split across workgroups and merged by `attention_combine`; without it every row is one pass.

Pitfalls: `dim <= 256` and a multiple of 4; `hq % hkv == 0`; `max_keys` must be at least the longest `position + 1` of the batch, or keys past `max_keys` of a split row are dropped.

## 7. Mixed prefill and decode batches

Prefill runs of 16 or more consecutive positions go to the cooperative-matrix prefill kernel, the rest to the paged kernel through a row map:

```rust
use bellows_kernels::attention_plan;

let rows: Vec<(u32, u32)> = /* (sequence, position) of every batch row */;
let (blocks, mapped) = attention_plan(&rows, kernels.flash_block_rows(dim, shape.kv));
let bblocks = ctx.buffer_from(&bellows_core::u32_bytes(&blocks))?;
let bmapped = ctx.buffer_from(&bellows_core::u32_bytes(&mapped))?;
kernels.flash_attention(&mut rec, q.all(), k_pool.all(), v_pool.all(), out.all(), tables.all(), bblocks.all(), (blocks.len() / 4) as u32, shape)?;
kernels.paged_attention(&mut rec, q.all(), k_pool.all(), v_pool.all(), out.all(), info.all(), tables.all(),
    Some((bmapped.all(), mapped.len() as u32)), Some(scratch.all()), shape)?;
```

`flash_block_rows` is `None` when the device has no prefill build for that head size (no cooperative matrices, or not enough shared memory); `attention_plan` then maps every row. Either list may be empty: `bellows-vk` allocates at least 4 bytes for any buffer, and the launchers return early for zero blocks or zero mapped rows. *Unverified:* that `Context::upload` of zero bytes succeeds; the tests do not upload an empty list.

## 8. Mixture of experts

```rust
use bellows_kernels::MoeShape;

let shape = MoeShape { rows, experts: 128, top_k: 8, cap: rows };
kernels.moe_route(&mut rec, router_logits.all(), weights.all(), lists.all(), counts.all(), shape, true)?;
// gate|up of every expert stacked [E * 2 inter, dim]; x rows are token rows (xdiv = top_k)
kernels.moe_matmul(&mut rec, xn.all(), gate_up, gu.all(), [lists.all(), counts.all()], shape, 2 * inter, dim, top_k, false)?;
kernels.silu_mul(&mut rec, gu.all(), act.all(), rows * top_k, inter)?;
// down [E * dim, inter]; x rows are the pairs' own rows (xdiv = 1)
kernels.moe_matmul(&mut rec, act.all(), down, y.all(), [lists.all(), counts.all()], shape, dim, inter, 1, false)?;
kernels.moe_combine(&mut rec, h.all(), y.all(), weights.all(), rows, dim, top_k)?;
```

`moe_route` zeroes `counts` itself, and `counts` needs `2 * experts + rows * top_k + 8` words (the experts' counts, then the matvec's tile table). Pitfalls: `cap >= rows`; `experts <= 1024`, `top_k <= min(16, experts)`; `moe_matmul` takes no bias; for GGUF experts call `prepare_gguf(types, true)` first.

## 9. Gated DeltaNet (Qwen3.5 linear attention)

From `bellows-model` (`dense.rs`): the input projection row holds the convolution channels, then z, b and a.

```rust
use bellows_kernels::{DeltaShape, DELTA_HEAD_DIM};

let d = DELTA_HEAD_DIM;                                  // 128, the only build
let cd = (2 * k_heads + v_heads) * d;                    // conv channels (q, k, v)
let vd = v_heads * d;
let pw = cd + vd + 2 * v_heads;                          // floats per projection row
kernels.conv1d(&mut rec, [proj.all(), conv_w.all(), conv_state.all(), conv_info.all(), positions.all(), conv.all()], rows, cd, pw)?;
kernels.conv_state(&mut rec, proj.all(), conv_state.all(), runs.all(), n_runs, cd, pw)?;
let shape = DeltaShape { k_heads, v_heads, channels: cd, pstride: pw, z_off: cd, b_off: cd + vd, a_off: cd + vd + v_heads, eps: 1e-6, tiled: false };
kernels.gated_delta(&mut rec, [conv.all(), proj.all(), a_log.all(), dt_bias.all(), norm_w.all(), delta_state.all(), runs.all(), out.all()], n_runs, shape)?;
```

`conv_info [rows, 3]` = (state slot, first row of the row's sequence in the batch, that sequence's first position in the batch); `runs [n, 4]` = (first row, rows, state slot, first position). `conv_state` must run after `conv1d` (it overwrites the state `conv1d` reads). Set `tiled: true` for GGUF files (llama.cpp's value-head order).
