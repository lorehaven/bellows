---
title: Configuration
parent: bellows-server
grand_parent: Crates
nav_order: 3
---

`bellows-server` reads **no environment variables** (the source has no `env::var`). It reads one file, `generation_config.json`, and only when the caller asks for it through `GenerationDefaults::from_model_dir`. Everything else is passed in code: `ServerOptions`, `GenerationDefaults`, and the parts given to `Server::new`. The [bellows-engine](../bellows-engine/configuration.md) limits (KV pool, batch budget, `max_pending`) are set on the engine before it is handed over.

## `ServerOptions`

There is no `Default`; the last column is what `bellows serve` (`crates/bellows/src/main.rs`) puts in each field, for orientation. Flag reference: [the command-line tool](../../cli/bellows/index.md).

| Field | Type | Used for | `bellows serve` value |
|---|---|---|---|
| `served_model_name` | `String` | `id` in `/v1/models`, `model` in responses, the `model_name` label on `/metrics`; a request's `model` must equal it or `root`, else 404 ``The model `X` does not exist.`` | `--served-model-name`, else the model argument as given |
| `root` | `String` | `root` in `/v1/models`; also accepted as a request's `model` | the resolved directory when the model argument is a path that exists, else the argument (a Hub id) |
| `task` | `Task` | which routes work (see [API: Task](api.md#task)) | from `--task`, `--runner`, `--convert`, or `Classify` when the model is an encoder; default `Generate` |
| `tool_parser` | `bool` | parse `<tool_call>` blocks (hermes JSON or Qwen3-Coder XML) out of chat output when `tools` are given with `tool_choice` `"auto"` (or absent); when `false`, such a request is refused with 400 | `--enable-auto-tool-choice` together with `--tool-call-parser hermes`, `qwen3_coder`, `qwen3_xml` or `qwen` (one parser reads both forms) |
| `reasoning_parser` | `Option<bool>` | `None`: no reasoning split. `Some(false)`: output may open with `<think>` (Qwen3), or starts inside the block when the rendered prompt opened it (`budget::Start::of`). `Some(true)`: output starts inside the block (DeepSeek-R1). Also delays guided decoding until `</think>` | `--reasoning-parser qwen3` -> `Some(false)`, `deepseek_r1` -> `Some(true)` |
| `max_model_len` | `u32` | prompt and `max_tokens` checks (prompt must be shorter than it; `prompt + max_tokens <= max_model_len`), embedding/score input limits, `max_model_len` in `/v1/models` and `/tokenize` | `--max-model-len`, else the model's `max_position_embeddings` (cross-encoders: capped at the encoder's maximum) |
| `eos` | `Vec<u32>` | the only tokens allowed once guided output is complete; EOS handling of the guided constraint | the model's EOS ids plus `GenerationDefaults::eos` (cross-encoders: empty) |
| `vision` | `Option<VisionConfig>` | when `Some`, chat messages may carry `image_url`/`image` parts (base64 `data:` URLs only); the image placeholder token and preprocessing settings come from it | the model's vision config when its vision tower was loaded (not when `--limit-mm-per-prompt` gives 0 images) |
| `reasoning_budget` | `Option<budget::Budget>` | chat: tokens of reasoning before `</think>` is forced, and the tokens written then (the message, then `</think>`); `None`: no limit | `--reasoning-budget N` with `--reasoning-budget-message`, built by `Budget::new` (`None` when the tokenizer has no `</think>`) |
| `max_images` | `Option<usize>` | most images per chat request: more gives 400 `At most {max} image(s) may be provided in one prompt.` | `--limit-mm-per-prompt` (`{"image": N}` or `image=N`), else `None` |

Interactions to keep consistent when building `ServerOptions` yourself:

* `eos` should equal the EOS list given to `Engine::new` (`bellows serve` passes the same merged list to both). The engine decides when a request stops; `eos` here only tells the guided-decoding constraint which tokens end the output.
* `max_model_len` should equal the model's `max_model_len()`; the server's check gives the OpenAI-style error text, the engine's check is the backstop.
* `vision: Some(..)` with a model whose `Model::prepare_images` is the default makes every image request fail in the engine (`this model takes no images`).

## `GenerationDefaults`

`GenerationDefaults::from_model_dir(dir)` reads `generation_config.json`: `do_sample`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `eos_token_id` (details: [API](api.md#generationdefaultsfrom_model_dir)). `bellows serve --generation-config auto` (the default) uses it; any other value (`vllm`) uses `GenerationDefaults::default()` (vLLM's neutral defaults: temperature 1, top-p 1, top-k off, min-p 0, repetition penalty 1).

Request fields override these per request; the request-level validation (`temperature >= 0`, `top_p` in (0, 1], `min_p` in [0, 1], `repetition_penalty > 0`, `n` in 1..=16, at most 20 logprobs) applies to the merged values.

## Fixed limits

| Limit | Value | Where |
|---|---|---|
| Request body | 64 MiB (`64 << 20` bytes) | `BODY_LIMIT` in `src/handlers.rs`; larger bodies get 413 `the request body is over 64 MiB` |
| `n` choices | 1 to 16 | `Generation::parse` |
| Logprobs per token | 20 (`MAX_LOGPROBS`, vLLM's default `--max-logprobs`) | `src/api.rs` |
| SSE buffer | 64 events per stream | `stream` in `src/handlers.rs` |
| Graceful shutdown | 25 s | `quench-http`'s `DEFAULT_GRACEFUL_TIMEOUT` |

None of these is configurable.
