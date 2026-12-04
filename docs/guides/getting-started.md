---
title: Getting started
parent: Guides
nav_order: 1
---

From a checkout to a served model.

## Requirements

* A GPU with a Vulkan 1.2 (or newer) driver that has `VK_KHR_push_descriptor`. Bellows is developed and tested on AMD RDNA3 (Radeon RX 7900 XTX) with Mesa's RADV; RDNA4 is the deployment target. The cooperative-matrix GEMM needs f16 cooperative matrices with the 16x16x16 shape (`VK_KHR_cooperative_matrix`); without it, matrix products use the matrix-vector kernels and prefill is much slower. NVIDIA and Intel drivers are not tested.
* The Vulkan loader (`libvulkan.so.1`).
* Rust 1.90 or newer, and access to the `ennor` registry for the Quench crates.

## Build

```bash
cargo build --release -p bellows
target/release/bellows devices
```

`bellows devices` lists what the driver offers; the first discrete GPU is used by default. The SPIR-V of the kernels is precompiled and checked in (`crates/bellows-kernels/spv`), so building needs no shader compiler; changing a shader does (`scripts/shaders.sh`, see [bellows-kernels](../crates/bellows-kernels/index.md)).

## Get a model

Bellows reads models from disk and does not download. Use the Hugging Face CLI:

```bash
hf download Qwen/Qwen3-1.7B
```

A Hub id then resolves through the Hugging Face cache (`HF_HUB_CACHE`, `HF_HOME/hub` or `~/.cache/huggingface/hub`). A directory with `config.json` or a `.gguf` file path works too.

## Try it

```bash
bellows generate Qwen/Qwen3-1.7B "Why is the sky blue?" --chat --max-tokens 200
```

## Serve it

```bash
bellows serve Qwen/Qwen3-1.7B --port 8000 --max-model-len 8192
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

Any OpenAI client works against `http://localhost:8000/v1`. The flags are `vllm serve`'s; see [Commands](../cli/bellows/commands.md).

## Next

* Which models and formats load: [Supported models](models.md).
* Running next to a desktop or other models: [GPU memory and resource guards](gpu-memory.md).
* The container image: [Deployment](deployment.md).
