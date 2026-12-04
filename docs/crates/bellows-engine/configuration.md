---
title: Configuration
parent: bellows-engine
grand_parent: Crates
nav_order: 3
---

`bellows-engine` reads **no environment variables and no files** (the source contains no `env::var` and no file access). Everything is set in code:

| Setting | Where | Default | Notes |
|---|---|---|---|
| KV blocks in the pool | `Model::num_blocks()` | the model's | read once in `Engine::with_prefix_caching` |
| Tokens per block | `Model::block_size()` | the model's | read on every scheduling decision |
| Longest sequence | `Model::max_model_len()` | the model's | prompt limit `max_model_len - 1` for generation; `Length` finish at `max_model_len` tokens |
| Token budget per forward pass | `Model::max_batch_tokens()` | the model's | prefill chunk size and decode slots share it |
| Sequences per forward pass | `Model::max_seqs()` | the model's | also the number of recurrent state slots; read once for the slots |
| Prefix caching | `Engine::new` (on) or `Engine::with_prefix_caching(model, eos, caching)` | on | forced off for non-causal or recurrent models |
| End-of-sequence ids | `eos` argument of `Engine::new` / `with_prefix_caching` | none | a request's `ignore_eos` skips them; `stop_tokens` add more per request |
| Request cap | `HandleOptions::max_pending` | `0` (no limit) | advisory; checked by `EngineHandle::has_room`, not by `submit` |
| Fatal hook | `HandleOptions::on_fatal` | `None` | runs on the engine thread after a lost device, before the thread exits |
| Sampling | `SamplingParams` per request | see [API: SamplingParams](api.md#samplingparams) | no validation in this crate |
| Constraint retries | constant `MAX_REJECTIONS` (private) | 16 | not configurable |
| top-p first pass | constant `TOP_P_CANDIDATES` (private) | 1024 | not configurable |
| Idle back-off | engine thread | 1 ms sleep when a step computed nothing but work remains | not configurable |
| Sampling threads | `std::thread::available_parallelism()` | 4 if unknown | capped by the number of sequences sampled in the step |

For `DenseModel` and `EncoderModel` the model values come from `bellows_model::ModelOptions` (`max_model_len`, `max_batch_tokens`, `max_seqs`, `block_size`, `kv_blocks`, `gpu_memory_utilization`, ...); see [bellows-model](../bellows-model/index.md).

## How `bellows serve` sets them

The `bellows` binary (`crates/bellows/src/main.rs`) maps its vLLM-style flags as follows (full flag reference: [the command-line tool](../../cli/bellows/index.md)):

| Flag | Default | Goes to |
|---|---|---|
| `--max-model-len` | the model's `max_position_embeddings` | `ModelOptions::max_model_len` -> `Model::max_model_len()` |
| `--max-num-batched-tokens` | 2048 | `ModelOptions::max_batch_tokens` (raised to `max_model_len` for embedding and cross-encoder models, which take prompts whole) |
| `--max-num-seqs` | 256 | `ModelOptions::max_seqs` |
| `--block-size` | 16 | `ModelOptions::block_size` |
| `--gpu-memory-utilization`, `--gpu-memory-reserve`, `--num-gpu-blocks-override` | 0.9, 1.0 GiB, none | the KV pool size -> `Model::num_blocks()` |
| `--no-enable-prefix-caching` | off (caching on) | `Engine::with_prefix_caching(.., !flag)` |
| `--max-pending-requests` | 1024 | `HandleOptions::max_pending` |
| (always) | | `HandleOptions::on_fatal`: print `bellows: exiting: {why}`, `std::process::exit(70)` |
| `--generation-config auto` | `auto` | default `SamplingParams` from `generation_config.json` (bellows-server's `GenerationDefaults`) and extra EOS ids |

The cross-encoder path (`--runner pooling --convert classify`) uses `Engine::new(encoder, Vec::new())`: no EOS ids, prefix caching requested but off because the model is not causal.
