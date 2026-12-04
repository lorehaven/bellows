---
title: "API: cpu"
parent: bellows-model
nav_order: 11
---

`bellows_model::cpu` (`src/cpu.rs`): the decoders and encoders on the CPU, for serving (`bellows ... --device cpu`). They run the engine's [`Batch`](api-dense.md#batch)es like the GPU models, so the engine, the server and the API are the same. Unlike the f32 references ([reference](api-reference.md)), which exist to check the GPU, these are built for speed on the [`bellows_core::cpu`](../bellows-core/api-cpu.md) kernels: bf16 weights, f32 compute, one persistent thread pool per model.

## `CpuOptions`

| Field | Type | Meaning |
|---|---|---|
| `threads` | `usize` | Threads of the model's pool (the calling thread counts as one). |
| `kv_bytes` | `u64` | RAM for the decoder's KV cache. Default 4 GiB. |

`default_threads() -> usize`: physical cores, counted from `/sys/devices/system/cpu/*/topology` (distinct `(physical_package_id, core_id)` pairs), capped by `available_parallelism`; `available_parallelism` when the topology is unreadable.

## `cpu_unsupported(config: &ModelConfig) -> Option<String>`

Why a decoder cannot run on the CPU, or `None`: hybrid models (gated DeltaNet layers), MoE and gated attention output are refused.

## `CpuModel`

A dense decoder (`pub config: ModelConfig`, `pub options: ModelOptions`).

* `CpuModel::load(dir, options, cpu) -> Result<CpuModel>`: reads the safetensors checkpoint, fuses q/k/v and gate/up into one matrix each, rounds the weights to bf16 and precomputes the rotary table for `max_model_len`. Errors: what `cpu_unsupported` names; a KV cache too small for one `max_model_len` sequence (the message gives the GiB per 1000 tokens).
* The KV cache is paged like the GPU's: per layer `[blocks, block_size, kv_heads, head_dim]` bf16 for K and V, `kv_bytes / (2 · 2 · block_size · kv_heads · head_dim · layers)` blocks. Prefix caching works as on the GPU.
* `forward(&self, batch) -> Result<BatchOutput>`: per layer RMS norm, the fused qkv product, q/k norms and rotary (on the pool), K and V into the cache, attention, o, residual, RMS norm, gate/up, SiLU · up, down, residual; then the logits or hidden states of the batch's outputs. Attention runs one task per (run of up to 16 consecutive rows of one sequence, KV head): the keys and values are converted from bf16 once per task and multiplied as two small matrix products, with the causal mask applied in the softmax. Batches with images, out-of-pool blocks or positions past `max_model_len` are refused.
* `num_blocks`, `block_size`, `hidden_size`, `vocab_size`, `threads`, `bytes` (weights + KV cache).

## `CpuEncoder`

A RoBERTa-family cross-encoder (`pub config: EncoderConfig`, `pub options: ModelOptions`), as [`EncoderModel`](api-encoder.md#encodermodel) on the GPU: every sequence must arrive whole in one batch; nothing is cached (the blocks only satisfy the engine's bookkeeping).

* `CpuEncoder::load(dir, options, cpu) -> Result<CpuEncoder>`.
* `forward`: embeddings + positions → layer norm → per layer qkv, bidirectional attention (one task per (sequence, head), two small matrix products), o, residual, layer norm, up, GELU, down, residual, layer norm (norms and GELU on the pool); then the classifier head on each sequence's first token. The output's `hidden` holds the label logits.
* `num_blocks`, `block_size`, `labels`, `threads`.

## Profiling

With `BELLOWS_CPU_PROFILE` set, both models time each part of their forward passes and print the totals to stderr when dropped:

```text
bellows: CPU time per part (of 16.04s in forward passes):
  norm           406.1 ms   2.5%      448 calls
  matmul       11409.8 ms  71.2%      896 calls
  ...
```

## Tests

`tests/cpu.rs`: tiny Qwen3 and Qwen2 (biases, tied embeddings) decoders against [`ReferenceModel`](api-reference.md) through the paged cache with chunked prefill and decode; the KV-cache and batch refusals; a tiny encoder against `ReferenceEncoder`; and, when the models are in the HF cache, Qwen3-Embedding-0.6B (cosine > 0.999 to the reference) and bge-reranker-v2-m3 (within 0.05, relevant documents ranked first).
