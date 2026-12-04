---
title: Architecture
parent: Guides
nav_order: 2
---

How the crates divide the work, and what happens to a request.

## Crates

```text
bellows (CLI) ──► bellows-server ──► bellows-engine ──► bellows-model ──► bellows-kernels ──► bellows-vk
                      │   │                                  │                  │
                      │   └► bellows-guide                   └► bellows-tokenizer
                      └► bellows-chat ──► bellows-tokenizer        bellows-core (dtypes, CPU reference ops)
```

| Crate | Responsibility |
|---|---|
| [bellows-vk](../crates/bellows-vk/index.md) | Vulkan through hand-written FFI: the loader is opened with `dlopen`, entry points are loaded by name, and a safe API (`Context`, `Buffer`, `Kernel`, `Recorder`) sits on top. Memory budget, queue priority, hang timeout. The crate with `unsafe` (besides one call in bellows-core's CPU kernels). |
| [bellows-core](../crates/bellows-core/index.md) | Number formats (bf16, f16, FP8) and CPU reference implementations of every operation, used by tests and the CPU reference model. |
| [bellows-kernels](../crates/bellows-kernels/index.md) | The GLSL compute shaders, compiled to SPIR-V ahead of time, and one launcher per kernel that checks shapes and records the dispatch. |
| [bellows-tokenizer](../crates/bellows-tokenizer/index.md) | Byte-level BPE and SentencePiece tokenizers from `tokenizer.json`, or from a GGUF file's vocabulary. |
| [bellows-model](../crates/bellows-model/index.md) | Reading checkpoints (safetensors, GGUF), the model configurations, and the architectures: `DenseModel` (decoders, including MoE and hybrid layers), `EncoderModel` (cross-encoders), the vision tower. Device memory sizing. |
| [bellows-engine](../crates/bellows-engine/index.md) | The scheduler (continuous batching, chunked prefill), the paged KV cache with prefix caching, sampling, and the engine thread (`EngineHandle`). |
| [bellows-chat](../crates/bellows-chat/index.md) | Chat templates (Jinja via `quench-template`), incremental detokenisation, stop strings, reasoning and tool-call parsing. |
| [bellows-guide](../crates/bellows-guide/index.md) | Structured output: JSON schemas and choices compiled to a byte-level matcher that masks tokens. |
| [bellows-server](../crates/bellows-server/index.md) | The OpenAI-compatible HTTP API on `quench-http`. |

## Threads

* **The engine thread** owns the model and the GPU. It loops: take new requests, schedule a batch, run one forward pass, sample, send events to each request's sink. One forward pass is one or a few GPU submissions; the thread waits on their fences.
* **The HTTP runtime** (tokio, multi-threaded) parses requests, renders templates, tokenizes, submits to the engine through a channel, and turns engine events into responses or server-sent events.

Nothing else touches the GPU. A request's sink returning false (the client went away) aborts its sequences.

## A chat request

1. `POST /v1/chat/completions` arrives; the body is parsed and checked (`Generation::parse`).
2. The messages are rendered with the model's chat template; images are decoded and preprocessed.
3. The prompt is tokenized; length checks against `max_model_len`; the pending-request cap is checked.
4. `n` engine requests are submitted (one per choice), with a token constraint when structured output was asked for.
5. On the engine thread, the scheduler admits the sequences when KV blocks are free, reusing cached prefix blocks. Prompts are prefilled in chunks of up to `--max-num-batched-tokens` tokens, mixed with decode steps of running sequences.
6. Each forward pass embeds the tokens, runs the layers (attention over the paged KV cache, or the gated delta rule for linear-attention layers; dense or MoE feed-forward), and computes logits only for the rows that need them.
7. Logits are sampled on the CPU (penalties, temperature, top-k, top-p, min-p, the constraint's mask); each token goes to the request's sink.
8. On the HTTP side each token goes through the text pipeline: detokenise, match stop strings, split `<think>` reasoning, hold back tool-call markup. The result is a JSON body or a stream of chunks.

## GPU work

Weights stay on the device in their stored format (bf16, FP8 blocks, int4 groups, GGUF blocks) and are decoded inside the matrix kernels. Decode steps (few rows) use matrix-vector kernels that stream the weights once; prefill uses a cooperative-matrix GEMM. A forward pass is recorded into a command buffer and submitted; long passes are split across several submissions (see [GPU memory and resource guards](gpu-memory.md)). The kernels are described in [bellows-kernels](../crates/bellows-kernels/index.md).
