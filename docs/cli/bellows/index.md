---
title: bellows
parent: Command-line tool
nav_order: 1
has_children: true
permalink: /cli/bellows/
---

`bellows` is the command line of the engine: `bellows serve` is the OpenAI-compatible server that replaces `vllm serve` (same flags, same startup lines, same routes forge calls), and `generate`, `embed`, `bench` and `devices` are one-off tools for checking a model or a GPU.

* Crate `bellows` (`crates/bellows`), version `0.4.0`, edition 2024, `rust-version = "1.90"`, MIT.
* Argument parsing: `quench-args` (derive). The HTTP server is the [bellows-server](../../crates/bellows-server/index.md) crate on `quench-http` and `tokio`.
* Runs on one Vulkan GPU, or on the CPU with `--device cpu` (dense Qwen3/Qwen2 decoders and the encoders; see [Deployment](../../guides/deployment.md#on-the-cpu)).

## Install

From the registry (once released), with `anvil install` (the workspace's `.anvil.toml` lists `bellows` under `[install]`) or Cargo:

```bash
cargo install bellows --registry ennor
```

From the workspace:

```bash
cargo build --release -p bellows        # target/release/bellows
```

The binary loads the Vulkan loader (`libvulkan.so.1`) at run time, so the machine needs a Vulkan driver: Mesa's RADV for AMD GPUs. A container image is built by the workspace's `Dockerfile`; see [Deployment](../../guides/deployment.md).

## Commands

| Command | Purpose |
|---|---|
| `bellows devices` | List the Vulkan devices and their capabilities. |
| `bellows serve` | Serve a model over the OpenAI API (vLLM-compatible flags). |
| `bellows generate` | Generate from one prompt (`--chat` applies the chat template). |
| `bellows embed` | Embed texts (last-token pooling, L2-normalised), printed as JSON lines. |
| `bellows bench` | Measure prefill and decode throughput, and with `--profile` the GPU time per kernel. |

Every command and flag: [Commands](commands.md). Environment variables and model resolution: [Configuration](configuration.md). Worked sessions: [Recipes](recipes.md).

## Global options

`bellows --help` (`-h`) and `bellows --version` (`-V`, prints `bellows 0.4.0`). There are no other global options: every flag belongs to a command.

## The model argument

Every command that loads a model takes it in the same form (`bellows_model::resolve`):

1. a `.gguf` file (an existing file whose name ends in `.gguf`; for a split model, the first `-00001-of-0000N.gguf` part),
2. a directory that contains `config.json` (a Hugging Face checkpoint: `config.json`, `*.safetensors`, `tokenizer.json`, and optionally `generation_config.json` and a chat template),
3. a Hub id such as `Qwen/Qwen3-0.6B` that is **already** in the Hugging Face cache. Bellows does not download.

See [Configuration](configuration.md) for the cache lookup.

## Output streams

Results go to standard output (generated text, embedding JSON lines, the benchmark table, the device list). Progress and diagnostics go to standard error, each line prefixed with `bellows: ` (for example `bellows: loaded <path> (32 layers) on <GPU> in 9.5s: 25625 KV blocks of 16 tokens, 19.19 GiB on the device`).

## Exit codes

| Code | When |
|---|---|
| `0` | Success; for `serve`, a clean shutdown after `SIGTERM` or `SIGINT`. |
| `1` | Any error: bad flags, a model that cannot be loaded or does not fit, a failed request in `generate`/`embed`/`bench`, a port that cannot be bound. The message is printed as `bellows: <error>`. |
| `70` | `serve` only: the GPU hung (a submission ran past `--gpu-timeout`) or the device was lost. The engine fails every request and the process exits so a supervisor (Kubernetes, Switchboard) restarts it. Printed as `bellows: exiting: <reason>`. |
| `2` | Argument errors reported by `quench-args` before anything runs: an unknown flag, a missing value, no subcommand. The message starts with `error:` and is followed by the usage line. |
