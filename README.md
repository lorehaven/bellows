# Bellows

A small LLM inference engine and OpenAI-compatible server in Rust, running on the GPU
through **Vulkan compute** on the open RADV driver. It is meant to replace ROCm + vLLM in the
homecloud estate: one binary, no Python, no ROCm, no per-architecture GPU builds.

> **Status: M1 (serving core), 2026-12-04.** `bellows serve` speaks the vLLM/OpenAI API with
> continuous batching, a paged KV cache, chat templates, tools, reasoning, streaming and
> embeddings. It is verified on lorien but not yet deployed, and there is no quantization yet.
> The plan is in [docs/plan.md](docs/plan.md).

## What works

* `bellows serve MODEL [vLLM flags]`: an OpenAI-compatible server. Routes:
  * `/v1/chat/completions` and `/v1/completions`, with SSE streaming
  * `/v1/embeddings`
  * `/v1/models`, `/health`, `/metrics` (vLLM metric names)
  * `/tokenize`, `/detokenize`

  For example:

  ```sh
  bellows serve Qwen/Qwen3-1.7B --max-model-len 8192 --enable-auto-tool-choice \
      --tool-call-parser hermes --reasoning-parser qwen3
  bellows serve Qwen/Qwen3-Embedding-0.6B --runner pooling --convert embed
  ```
* `bellows devices`: lists Vulkan devices.
* `bellows embed MODEL TEXT...`: embeddings (last-token pooling, L2-normalised) as JSON lines.
  Qwen3-Embedding-0.6B gives cosine 0.99995 against vLLM on the cluster for the same texts.
* `bellows generate MODEL PROMPT [--chat]`: a sampled continuation, streamed to stdout. The
  defaults come from `generation_config.json`; override them with `--temperature`, `--top-p`,
  `--top-k` and `--seed`.

```sh
cargo build --release
./target/release/bellows devices
./target/release/bellows embed Qwen/Qwen3-Embedding-0.6B "What is the capital of China?"
./target/release/bellows generate Qwen/Qwen3-Embedding-0.6B "The capital of France is" --max-tokens 20
```

`MODEL` is a directory with `config.json`, or a Hub id already in the HF cache
(`$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`).

## Crates

| Crate | What |
| --- | --- |
| `bellows-vk` | Vulkan through hand-written FFI behind a safe API. **The crate with `unsafe`** (plus one call in `bellows-core`, below). |
| `bellows-kernels` | GLSL compute kernels, checked-in SPIR-V, typed launchers |
| `bellows-core` | number formats (bf16, f16, FP8), CPU reference ops |
| `bellows-tokenizer` | byte-level BPE, SentencePiece BPE and Unigram from `tokenizer.json` or a GGUF file, special tokens |
| `bellows-model` | safetensors and GGUF, `config.json`, the decoders (dense, MoE, Qwen3.5 hybrid), the vision tower and cross-encoders on the GPU, the CPU reference model |
| `bellows-engine` | continuous-batching scheduler, KV block allocator, sampler, engine thread |
| `bellows-chat` | HF chat templates (on `quench-template`), streaming detokeniser, stop strings, hermes tool calls, `<think>` |
| `bellows-server` | the OpenAI/vLLM HTTP API on `quench-http` |
| `bellows` | the CLI |

Dependencies from crates.io: only `tokio`, which the server needs because `quench-http` runs on
it. Everything else comes from our own crates on the Warehouse registry `ennor`: `quench-serde`,
`quench-args`, `quench-template` and `quench-http`.

## Development

```sh
cargo test --release --workspace      # GPU tests need a Vulkan device; BELLOWS_SKIP_GPU=1 skips them
BELLOWS_REQUIRE_MODELS=1 cargo test --release --workspace   # fail, not skip, when a test model is missing
scripts/shaders.sh                    # after editing crates/bellows-kernels/glsl (needs glslc, spirv-val)
```

* Kernels are tested one by one against `bellows-core::ops`; the model test checks the GPU
  forward against the CPU reference model and needs Qwen3-Embedding-0.6B in the HF cache
  (or `BELLOWS_TEST_MODEL=<dir>`).
* `spv_matches_sources` fails when a `.spv` is stale (skipped if `glslc` is missing).
* `BELLOWS_DEVICE=<index>` picks a device; `BELLOWS_VULKAN_LIBRARY` overrides `libvulkan.so.1`.

### The `unsafe` exception

Vulkan is a C API, so `bellows-vk` uses `unsafe` for FFI: `dlopen` of the loader, the entry
points, and copies into mapped memory. Each block has a `SAFETY:` note
(`clippy::undocumented_unsafe_blocks` is denied); the contract is in the crate docs; the crate's
tests run on a real device.

`bellows-core` has one more: a single `unsafe` call that enters the AVX-512 BF16 matrix kernels
of `--device cpu` after a run-time check that the CPU (and OS) support them; without it a CPU
without the instructions would stop with an illegal instruction. The crate denies
`unsafe_code` and allows it on that one function; why the call is sound is written next to it
(`crates/bellows-core/src/cpu_bf16.rs`) and in the crate docs. Every other crate sets
`unsafe_code = "forbid"`.

The binary must be linked dynamically (it opens `libvulkan` with `dlopen`): the container image (`Dockerfile`) builds it against musl with `-C target-feature=-crt-static` and runs it on Alpine with Mesa's RADV.
