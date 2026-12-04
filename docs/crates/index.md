---
title: Crates
nav_order: 3
has_children: true
permalink: /crates/
---

Every library crate of the workspace has a section with the same shape: an overview (`index`), a usage guide, and a reference of its public API, plus configuration, errors and internals pages where the crate has them. The `bellows` binary crate is documented as the [command-line tool](../cli/index.md).

| Crate | Role | Depends on |
|---|---|---|
| [bellows-core](bellows-core/index.md) | dtypes, conversions and CPU reference ops | - |
| [bellows-vk](bellows-vk/index.md) | minimal Vulkan compute layer: hand-written FFI behind a safe API, the only crate with `unsafe` | - |
| [bellows-tokenizer](bellows-tokenizer/index.md) | `tokenizer.json` tokenizers (byte-level BPE, SentencePiece) and GGUF vocabularies | `quench-serde` |
| [bellows-kernels](bellows-kernels/index.md) | GLSL compute kernels (precompiled SPIR-V) and their launchers | `bellows-vk` |
| [bellows-chat](bellows-chat/index.md) | chat templates, incremental detokenisation, stop strings, tool-call parsing | `bellows-tokenizer`, `quench-template` |
| [bellows-guide](bellows-guide/index.md) | structured output: JSON schemas compiled to a byte-level matcher | `quench-serde` |
| [bellows-model](bellows-model/index.md) | model loading (safetensors, GGUF, config) and the architectures | `bellows-kernels`, `bellows-tokenizer` |
| [bellows-engine](bellows-engine/index.md) | sampling, scheduling and KV cache management | `bellows-model` |
| [bellows-server](bellows-server/index.md) | the OpenAI-compatible HTTP server as a library | all of the above, `quench-http` |
