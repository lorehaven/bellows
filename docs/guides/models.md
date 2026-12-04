---
title: Supported models
parent: Guides
nav_order: 3
---

What bellows loads, in which formats, and which models have been checked against a reference implementation. The exact config keys and tensor names are in [bellows-model](../crates/bellows-model/index.md).

## Architectures

| `config.json` `model_type` | Models | Notes |
|---|---|---|
| `qwen2` | Qwen2, Qwen2.5 | q/k/v biases. |
| `qwen3` | Qwen3, Qwen3-Embedding | q/k norm. |
| `qwen3_moe` | Qwen3 MoE (30B-A3B, ...) | Mixture of experts. |
| `qwen3_5`, `qwen3_5_text` | Qwen3.5 | Hybrid: gated delta-rule linear attention in most layers, gated full attention every few layers, interleaved M-RoPE; the vision tower when the checkpoint has one. |
| `llama` | Llama and Llama-architecture models (Bielik v3) | `rope_scaling` linear, llama3 and yarn. |
| `mistral` | Mistral-architecture models | Accepted by the config parser; no checkpoint tested. |
| `xlm-roberta`, `roberta`, `bert` | Cross-encoders such as `BAAI/bge-reranker-v2-m3` | Served for `/rerank` and `/score` only. |

Anything else is refused at load with `model type <type> (<architecture>)`.

Embeddings use the decoder with last-token pooling (Qwen3-Embedding); there is no encoder embedding model support (mean pooling of BERT-style models).

## Weight formats

| Format | How it is recognised | On the GPU |
|---|---|---|
| bf16 / f16 / f32 safetensors | tensor dtypes | bf16 (f16 and f32 converted at load) |
| FP8 (e4m3), per-tensor, per-channel or block scales | `F8_E4M3` tensors with `<name>_scale` (compressed-tensors, e.g. RedHatAI `FP8-dynamic`) or `<name>_scale_inv` (block-quantized checkpoints) | FP8 with f32 scales; activations stay in f32/f16 |
| int4, grouped | compressed-tensors `pack-quantized` (`<name>_packed`, e.g. `quantized.w4a16`) or AWQ (`qweight`, `qzeros`, `scales`) | 4-bit with per-group scale and zero |
| GGUF | a `.gguf` file | the GGUF blocks as stored (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_XXS, IQ2_XXS) |

`--quantization` never converts: the checkpoint decides. There is no on-the-fly quantization of bf16 checkpoints.

## GGUF files

A GGUF file is a complete model: bellows reads the configuration, the tokenizer and the chat template from its metadata. Supported GGUF architectures: `qwen35`, `qwen3`, `qwen3moe`, `qwen2`, `llama`. The conversions llama.cpp applies when it writes a GGUF are undone at load (norm weights stored as `1 + w`, `A_log` stored as `-exp(A_log)`, the rotary permutation of Llama q/k rows, the tiled order of Qwen3.5's value heads); the multi-token-prediction blocks at the end are skipped. Not supported from GGUF: vision towers, Llama 3.1 rope frequency factors (`rope_freqs`), other architectures (e.g. `qwen3next`, draft models).

The training context in the metadata is usually far more than the GPU holds: pass `--max-model-len`.

## Checked against reference implementations

These checks were run on lorien (Radeon RX 7900 XTX). "Token for token" means greedy decoding produced the same tokens as the reference for the test prompts.

| Model | Format | Reference | Result |
|---|---|---|---|
| Qwen3.5-9B (byteshape IQ4_XS 4.20 bpw) | GGUF | llama.cpp `llama-server` | token for token |
| Qwen3.8-27B (byteshape "IQ3_S" 3.23 bpw: the mix's name; its tensors are IQ3_XXS, IQ2_XXS, IQ4_XS, Q5_K, Q6_K and Q8_0, as `IQ3_S` itself is not supported) | GGUF | llama.cpp `llama-server` | token for token |
| Qwen3.5-9B-FP8-dynamic (RedHatAI) | FP8 safetensors | HF transformers, weights dequantized to bf16, CPU | token for token |
| Qwen3.5-0.8B (text) | bf16 | HF transformers logits (f32) | CPU reference model matches; GPU path matches the reference within 5e-4 relative |
| Qwen3.5-0.8B vision tower | bf16 | HF transformers (`picture.png`) | preprocessing, CPU tower, GPU tower and 3D positions match |
| Qwen3-30B-A3B-quantized.w4a16 (RedHatAI) | int4 safetensors | HF transformers, weights dequantized to bf16, CPU | token for token (40 greedy tokens of a chat prompt) |
| yujiepan/qwen3-moe-tiny-random (1 dense + 1 MoE layer) | bf16 | HF transformers logits (f32) | CPU reference within 1e-3, GPU within 7e-4 of the reference |
| Qwen3-Embedding-0.6B, Qwen2.5-0.5B, Bielik-4.5B-v3.0 (`llama`) | bf16 | the CPU reference model | GPU path matches |
| BAAI/bge-reranker-v2-m3 | bf16 | the CPU reference encoder | GPU path matches; tokenizer equals HF `tokenizers` |
| Llama-3.2-1B-Instruct (bartowski Q4_K_M; `rope_freqs` llama3 scaling) | GGUF | llama.cpp `llama-server` | tokenization identical (12 texts incl. Polish, CJK, emoji, code); a 2,412-token prompt gives the same greedy output; top-5 log-probabilities within 0.06 nats. Short greedy runs part on near-ties (top two within 0.13-0.25 nats), where llama.cpp's own scoring and generation disagree too (it quantizes activations to 8 bits for quantized matmuls) |

Not checked: a `mistral` model_type checkpoint, Llama 3.x safetensors checkpoints (GGUF checked above), AWQ against vLLM (the M3 exit criterion; vLLM does not start on lorien).

Known difference: JPEG images are decoded by `quench-image`, which upsamples chroma by nearest sample (libjpeg interpolates), so JPEG pixels can differ from PIL's by up to 72 levels at colour edges; PNG matches.
