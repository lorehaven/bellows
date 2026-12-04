# Gap report: bellows-server 0.1.0 (Rust API)

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * Engine errors are no longer all 400: `Event::Error` carries an `ErrorKind`, mapped to 400 (request), 500 (failed forward pass) or 503 (engine stopped), in responses and in mid-stream error events.
> * Left-recursive schemas no longer abort the process (fixed in bellows-guide).
> * `--tool-call-parser qwen3_xml` / `qwen3_coder`: Qwen3-Coder XML calls are parsed (bellows-chat `parse_tool_calls`), parameters typed by the request's tool schemas.
> * `min_tokens`: stop strings are not looked for in the first `min_tokens` tokens (vLLM).
> * The crate doc's route table lists every route; the `tool_parser` doc names the accepted parsers.
> * Tool-call ids come from the server counter (`chatcmpl-tool-{created:x}{counter:06x}`), unique per process; `tool_calls_are_parsed` checks two calls differ.
> * A body over 64 MiB gets 413 (`the request body is over 64 MiB`).
> * The unused `quench-core` dependency is removed (from the crate and the workspace).
> * `</think>` is found with `Tokenizer::added_token` (it is not a special token in Qwen3); a tokenizer without it still enforces the grammar from the first token (documented).
> * The end-to-end tests print `skipped: ...` without the Qwen3-1.7B tokenizer and fail under `BELLOWS_REQUIRE_MODELS`.
> * Partial `n` submission: `submit` fails only once the engine thread is gone, so nothing submitted runs; the earlier choices are marked aborted all the same.
> * Negative seeds: vLLM accepts any 64-bit integer too (`seed: int | None = Field(ge=_INT64_MIN, le=_INT64_MAX)` in its protocol); kept, documented.
> * `vllm:request_success_total`: vLLM v1 counts each child of an `n` request too (`_update_stats_from_finished` per request state), so per-choice counting stays; the counter now has vLLM's `finished_reason` label (`stop`, `length`).
> * Tests added: `/rerank` and `/score` (a one-logit fake), the busy and lost-device 503 paths, a client leaving a stream and graceful shutdown during a stream (13 end-to-end tests).
> * Images end to end: `images_reach_the_model` (14 end-to-end tests).
> * Still open: nothing.

Written with the new pages under `docs/crates/bellows-server/` (the Rust API only; the HTTP API is documented separately under `docs/server/`). Sources checked: `crates/bellows-server/src/{lib,api,guided,handlers,output}.rs`, `tests/server.rs`, `Cargo.toml`, the caller `crates/bellows/src/main.rs`, `quench-http` 0.1.19 from the registry cache, and `docs/plan.md`. `cargo test --release -p bellows-server`: 4 unit + 9 end-to-end tests passed (2026-12-04, with the Qwen3-1.7B tokenizer present in the HF cache).

## 1. Stale or wrong statements

There were no previous crate docs. Doc comments, the manifest and `plan.md` against the code:

* `src/lib.rs:1-12` (crate doc route table) lists `/health`, `/version`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/tokenize`, `/detokenize`, `/metrics`. `router()` (`src/lib.rs:165-188`) also registers `GET /ping`, `POST /rerank`, `/v1/rerank`, `/v2/rerank`, `/score`, `/v1/score`.
* `src/lib.rs:49` (`ServerOptions::tool_parser` doc): "`--enable-auto-tool-choice` with `--tool-call-parser hermes`". The CLI also sets it for `--tool-call-parser qwen3_xml`, `qwen3_coder` and `qwen` (`crates/bellows/src/main.rs:619`), but only the hermes JSON format is parsed; Qwen3-Coder's XML calls (`<function=...>`) are not recognised and would stay in the content.
* The task brief for this documentation mentions "api.rs types" as part of the public API. They are not: `mod api;` is private (`src/lib.rs:16`), so `ApiError`, `Fields`, `Generation`, `MAX_LOGPROBS`, `json_response`, `ApiResult` cannot be used by dependents. Same for `guided`, `handlers`, `output`. Documented as internals.
* `docs/plan.md:154-163` (M1 "done" list) gives the route list without `/ping`, `/rerank`, `/score` (they arrive later, `plan.md:291`). Not wrong for its date.

## 2. Undocumented in the code (now documented)

* `Task::Generate`, `Task::Embed`, `ServerOptions::{task, max_model_len}`, `GenerationDefaults::params`, every `Server` field, `Server::new`, `router` have no doc comments.
* `ServerOptions` has no `Default`; `Server::new` does not validate that options, engine, tokenizer and template belong together (EOS lists and `max_model_len` must be kept consistent by the caller).
* `GenerationDefaults::from_model_dir`: `do_sample: false` overrides `temperature`; `presence_penalty`/`frequency_penalty` in the file are ignored; `GenerationDefaults::eos` is not used by the server (only by the caller).
* `serve` needs a tokio runtime with signal and time drivers; graceful shutdown is `quench-http`'s 25 s.
* Fixed limits: 64 MiB request body (`src/handlers.rs:20`), `n` 1-16, 20 logprobs, 64-event SSE buffer.
* Response id and tool-call id formats.

## 3. Open questions and suspected bugs

* **Engine errors become 400** (`src/handlers.rs:699-702`, `838-842`, `976`, `1118`): every `Event::Error` is returned as `ApiError::bad` (non-streamed) or an SSE error with `"type": "BadRequestError", "code": 400`. That includes `forward pass failed: ...` and `the GPU is unusable: ...` (server/device faults) and `the request does not fit in the KV cache`. Clients and proxies that retry on 5xx will not retry these. Suggest 500/503 for engine-side failures.
* **One request can abort the process** through a left-recursive `$ref` in `guided_json` / `response_format.json_schema` / a tool's `parameters` (see the bellows-guide report): `Grammar::json_schema` accepts it, and the matcher overflows the stack on the engine thread during sampling.
* **Tool-call ids are not unique** (`src/handlers.rs:483-485`): `chatcmpl-tool-{unix_time ^ (name.len() << 8):x}{index:02x}`; two responses within the same second calling tools whose names have the same length get identical ids. OpenAI clients match tool results to calls by id within one conversation, so collisions across turns are possible.
* `src/handlers.rs:376`: with a reasoning parser and structured output, the constraint waits for the `</think>` special token; if the tokenizer has no such added token, `guide_after` is `None` and the grammar is enforced from the first token, which forbids the `<think>` block a reasoning model writes first.
* `src/handlers.rs:641-657` (`Job::submit`): if `EngineHandle::submit` fails part-way through the `n` choices, the request fails with 500 while the already submitted choices keep running until their next token is refused (their receiver is dropped with the `Job`). Minor waste.
* `Cargo.toml:20` declares `quench-core`, but no `quench_core::` path appears in `src/` (the `async_trait` attribute comes via `quench_http::async_trait`). Probably an unused dependency (`cargo machete` would tell); not removed (manifests are out of scope here).
* `src/api.rs` (`Generation::parse`): `seed` is read as `i64` and cast to `u64`, so negative seeds are accepted and wrap; vLLM rejects nothing here either, so this may be intended.
* `src/handlers.rs:72-75`: a body over 64 MiB answers 400 (`request body: ...`) rather than 413.
* `vllm:request_success_total` counts finished choices / inputs / pairs (an `n: 4` chat request adds 4), not HTTP requests. Unverified whether vLLM counts the same way.
* Not covered by tests: `/rerank`, `/score`, `/tokenize`, every 503 path, images end to end, client disconnect during a stream. The end-to-end tests silently pass (return early) when the Qwen3-1.7B tokenizer is not in the HF cache (`tests/server.rs:74-76`), so CI without that cache tests nothing.
