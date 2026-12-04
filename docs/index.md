---
title: Bellows
nav_order: 1
permalink: /
---

Bellows is an LLM inference engine written in Rust that runs on the GPU through Vulkan. It replaces ROCm and vLLM in the estate: one binary, `bellows`, serves a model over the same OpenAI-compatible API and command-line flags as `vllm serve`, and needs only a Vulkan driver (Mesa's RADV on AMD cards) instead of a ROCm stack and a Python environment.

* Models: Qwen2/2.5, Qwen3, Qwen3-MoE, Qwen3.5 (hybrid linear attention, with its vision tower), Llama, Mistral; XLM-RoBERTa/BERT cross-encoders for reranking. Weights in bf16, FP8, int4 (compressed-tensors, AWQ) safetensors checkpoints, or GGUF files (llama.cpp's block formats).
* Serving: continuous batching, chunked prefill, a paged KV cache with prefix caching, streaming, tool calls, reasoning output, structured output from JSON schemas, embeddings, rerank and score, Prometheus metrics with vLLM's names.
* Sharing the GPU: a memory reserve for other processes, low queue priority, a hang timeout that exits for a restart, and a cap on pending requests.
* Dependencies: the Rust standard library and the Quench framework crates (plus `tokio` under the HTTP server). The Vulkan layer is written by hand; it is the only crate with `unsafe` code.

The book has four parts:

* [Guides](guides/index.md): getting started, how bellows is built, supported models, GPU memory, deployment, performance and testing.
* [Crates](crates/index.md): one section per library crate, written like a crates.io page: overview, usage, and a reference of the whole public API.
* [Command-line tool](cli/index.md): every command and flag of `bellows`.
* [HTTP API](server/index.md): every route of `bellows serve`, with its OpenAPI document.

Quench and Forge have their own books.
