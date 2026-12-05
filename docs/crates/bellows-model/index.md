---
title: bellows-model
parent: Crates
nav_order: 6
has_children: true
permalink: /crates/bellows-model/
---

`bellows-model` (crate `bellows_model`) finds a model, reads its weights and configuration, and runs it on the GPU through [bellows-kernels](../bellows-kernels/index.md). It reads Hugging Face model directories (`config.json` plus `.safetensors` files, single or sharded) and GGUF files (llama.cpp's format, single or split), and runs three kinds of network: decoder language models ([`DenseModel`](api-dense.md#densemodel)), RoBERTa-family cross-encoders ([`EncoderModel`](api-encoder.md#encodermodel)) and the Qwen3.5 vision tower ([`VisionTower`](api-vision.md#visiontower)). Every GPU model has a CPU twin in f32 that exists to check it; the dense decoders and the encoders also have fast CPU versions for serving ([`CpuModel`](api-cpu.md#cpumodel), [`CpuEncoder`](api-cpu.md#cpuencoder)). It replaces what vLLM, PyTorch and HF transformers do for bellows: loading, quantized weights, the forward pass and the KV cache layout. Scheduling, sampling and the block manager live in [bellows-engine](../bellows-engine/index.md).

* Version: `0.4.0`. Edition 2024. `rust-version = "1.90"`. License MIT. No features. The workspace sets `unsafe_code = "forbid"`; the crate has no `unsafe`.
* Architectures (decoders): Qwen2/Qwen2.5, Qwen3, Qwen3-MoE, Qwen3.5 hybrids (gated `DeltaNet` linear attention + gated attention, interleaved M-RoPE), Llama, Mistral (accepted, untested). Encoders: XLM-RoBERTa / RoBERTa sequence classifiers (rerankers). Vision: the Qwen3.5 ViT. See [Architectures](architectures.md).
* Weight formats: bf16 / f16 / f32, float8 e4m3 (per-tensor, per-channel or block scales), int4 (compressed-tensors `pack-quantized`, AWQ GEMM), and 15 GGUF tensor types kept in their blocks on the device. See [Formats](formats.md).
* Batching: a forward pass is a flat list of rows over a paged KV cache; prefill chunks and decode tokens mix freely. All device memory is taken at load time. See [Memory](memory.md).

Verified results reported by the project (`docs/plan.md`; not re-run for this page): GGUF greedy output equals llama.cpp's (`llama-server`) token for token on Qwen3.5-9B IQ4_XS and Qwen3.8-27B "IQ3_S" (a mix named so; it holds no `IQ3_S` tensors, which are refused); Qwen3.5-9B-FP8-dynamic greedy output equals HF transformers'. The crate's own tests compare the CPU reference with HF transformers logits and the GPU path with the CPU reference (see [Testing](testing.md)).

## Install

```toml
[dependencies]
bellows-model = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
```

## Dependencies

| Crate | Why |
|---|---|
| [bellows-core](../bellows-core/index.md) | `DType`, bf16/f16/float8 conversions, CPU ops for the reference models (`matmul_t`, `rmsnorm`, `attention`, rotary tables, `RopeScaling`) |
| [bellows-kernels](../bellows-kernels/index.md) | the GPU kernels (`Kernels`), `KvFormat`, `WeightFormat`, attention planning, the GGUF i-quant tables |
| [bellows-vk](../bellows-vk/index.md) | `Context`, `Buffer`, `Recorder`: device memory, uploads, command submission, the live memory budget |
| [bellows-tokenizer](../bellows-tokenizer/index.md) | `Tokenizer::from_gguf` for the vocabulary stored in a GGUF file |
| `quench-serde` | JSON parsing of `config.json`, `preprocessor_config.json`, safetensors headers and indexes |
| `quench-image` (dev only) | decodes the PNG fixture in `tests/vision.rs` and in `examples/preprocess.rs` |

No other crates. `quench-image` is a dev-dependency only: the library takes already decoded RGBA pixels.

## Modules

| Module | Content | Reference |
|---|---|---|
| crate root | `Error`, `Result`, `resolve` | [API: crate root](api.md) |
| `config` | `ModelConfig` and its parts, read from `config.json` | [API: config](api-config.md) |
| `cpu` | `CpuModel`, `CpuEncoder`, `CpuOptions`: the models on the CPU for serving (`--device cpu`) | [API: cpu](api-cpu.md) |
| `dense` | `DenseModel`, `ModelOptions`, `Batch`, `Row`, `Output`, `BatchOutput`, `KvFormat` | [API: dense](api-dense.md) |
| `encoder` | `EncoderConfig`, `EncoderModel`, `ReferenceEncoder`, `is_encoder` | [API: encoder](api-encoder.md) |
| `gguf` | the GGUF file reader: `Gguf`, `GgufTensor`, `GgmlType`, `MetaValue` | [API: gguf](api-gguf.md) |
| `gguf_model` | a GGUF file seen as an HF checkpoint: config, tensor map, tokenizer, chat template | [API: gguf_model](api-gguf-model.md) |
| `reference` | `ReferenceModel`: the decoder on the CPU in f32 | [API: reference](api-reference.md) |
| `safetensors` | `Checkpoint`, `Linear`, `LinearFormat`, `TensorInfo` | [API: safetensors](api-safetensors.md) |
| `vision` | `VisionConfig`, `preprocess`, `VisionTower`, `ReferenceVision`, M-RoPE positions | [API: vision](api-vision.md) |

## Where to go next

* [Usage](usage.md): worked examples, from resolving a model to image prompts.
* API reference: [crate root](api.md), [config](api-config.md), [cpu](api-cpu.md), [dense](api-dense.md), [encoder](api-encoder.md), [gguf](api-gguf.md), [gguf_model](api-gguf-model.md), [reference](api-reference.md), [safetensors](api-safetensors.md), [vision](api-vision.md).
* [Configuration](configuration.md): `ModelOptions` fields, defaults and ranges; files and environment variables read.
* [Errors](errors.md): the `Error` variants and the messages each loader produces.
* [Architectures](architectures.md): every accepted `model_type`, the config keys read and what is refused.
* [Formats](formats.md): safetensors, quantized weights, GGUF byte layouts and the conversions undone at load.
* [Memory](memory.md): how device memory is sized, the KV pool, recurrent state, workspace, submission splitting.
* [Testing](testing.md): the test files, fixtures, the CPU reference, GPU and model requirements.
* Callers: [bellows-engine](../bellows-engine/index.md) runs `DenseModel` and `EncoderModel` behind its `Model` trait; the `bellows` binary loads them (see the command-line tool pages).

## Minimal example

Greedy next token for one prompt, on the first GPU (from `tests/qwen3.rs`, shortened):

```rust
use bellows_model::dense::{Batch, DenseModel, ModelOptions, Output, Row};
use bellows_vk::Context;

let dir = bellows_model::resolve("Qwen/Qwen3-Embedding-0.6B")?;   // directory, Hub id in the HF cache, or .gguf file
let ctx = Context::new(None)?;
let options = ModelOptions { max_model_len: 64, max_batch_tokens: 32, max_seqs: 4, block_size: 4, kv_blocks: Some(40), ..ModelOptions::default() };
let model = DenseModel::load(&ctx, &dir, options)?;

let prompt: &[u32] = &[785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315];
let batch = Batch {
    rows: prompt.iter().enumerate().map(|(p, &t)| Row { token: t, position: p as u32, seq: 0 }).collect(),
    tables: vec![vec![17, 3, 30]],                       // 3 blocks of 4 tokens cover positions 0..12
    outputs: vec![(prompt.len() as u32 - 1, Output::Logits)],
    ..Batch::default()
};
let out = model.forward(&batch)?;
let next = bellows_core::ops::argmax(&out.logits);      // out.logits.len() == model.vocab_size()
# Ok::<(), Box<dyn std::error::Error>>(())
```
