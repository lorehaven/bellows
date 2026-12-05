---
title: Internals
parent: bellows-server
grand_parent: Crates
nav_order: 4
---

How a request goes from HTTP to the engine and back, for users who embed the server or need to reason about its behaviour. The public module `budget` holds the reasoning budget (`Budget`, `Start`, the `Limited` constraint); the private modules are `api` (request fields, errors), `guided` (structured output), `handlers` (the endpoints) and `output` (the per-choice text pipeline). None of their items is reachable from outside the crate. The wire formats are in the [HTTP API reference](../../server/index.md); this page does not repeat them.

## Request flow

`router` registers one `Handler { server, kind }` per route (`Kind`: `Health`, `Version`, `Models`, `Metrics`, `Chat`, `Completions`, `Embeddings`, `Rerank`, `Score`, `Tokenize`, `Detokenize`). For POST routes the handler:

1. collects the body up to 64 MiB (a larger body: 413 `the request body is over 64 MiB`), requires UTF-8, parses it with `quench_serde::json::parse`, and requires a JSON object (each other failure: 400);
2. runs the endpoint, which returns `Result<Response, ApiError>`;
3. turns an `ApiError` into an OpenAI-shaped JSON error response.

GET routes never read a body. `/health` and `/ping` answer 200 with an empty body, or 503 `the engine has stopped (GPU error)` once `EngineHandle::stopped()` is true.

Generation endpoints run on the tokio worker that received the request until they submit to the engine; tokenisation and chat-template rendering happen there (CPU work on the async runtime). The engine runs on its own thread; its sinks send `(choice index, Event)` into a tokio unbounded channel that the handler (or its streaming task) reads.

## Errors

`api::ApiError { status: u16, message: String }` with constructors `bad` (400), `internal` (500), `unavailable` (503), a literal 404 for an unknown `model` and 413 for an oversized body. The response body carries the message twice, as vLLM does: `{"error": {"message", "type", "param": null, "code"}, "object": "error", "message", "type", "code"}`, with `type` = `BadRequestError` (400 and 413), `NotFoundError` (404), `ServiceUnavailableError` (503), `InternalServerError` (anything else).

Where statuses come from:

| Status | Cause |
|---|---|
| 400 | body/field validation; unsupported schema or tool choice; prompt too long; wrong task for the route; no chat template; an `Event::Error` of kind `Request` from the engine (`ApiError::engine`) |
| 404 | `model` names neither `served_model_name` nor `root` |
| 500 | `EngineHandle::submit` failed (`the engine has stopped`), the event channel closed before every choice finished (`the engine stopped`), or an `Event::Error` of kind `Internal` (`forward pass failed: ...`) |
| 503 | the engine thread has stopped, an `Event::Error` of kind `Unavailable` (`the GPU is unusable: ...`, or a forward pass that lost the device), or `EngineHandle::has_room(n)` is false (`the server is busy ({pending} requests pending); retry later`) |

In a **stream**, a failure after the response has started is sent as one SSE event `{"error": {"message", "type", "code"}}` with the status and type the error would have had as a response (400 `BadRequestError`, 500 `InternalServerError` or 503 `ServiceUnavailableError`), followed by the usage chunk (if asked) and `data: [DONE]`.

## Admission and `max_pending`

Every endpoint that submits work first calls `admit(server, n)` with the number of engine requests it is about to submit (`n` choices for chat/completions, one per input for embeddings, one per pair for rerank/score): 503 if the engine has stopped or `has_room(n)` is false. Only then are the requests submitted, so a multi-choice request is admitted or refused as a whole. The cap itself is the engine handle's `max_pending` (`--max-pending-requests`, default 1024 in `bellows serve`).

## Generation requests

`api::Generation::parse` reads the fields shared by chat and completions into: sampling parameters (starting from `Server::defaults.params`), `max_tokens` (`max_completion_tokens`, else `max_tokens`), `min_tokens`, `stop` strings, `stop_token_ids`, `ignore_eos`, `skip_special_tokens` (default true), `n` (1-16), `stream`, `stream_options.include_usage`, logprobs (chat: `logprobs: true` + `top_logprobs`; completions: `logprobs: <int>`; at most 20), and the structured-output grammar. `top_k: -1` (or any negative) means off. `seed` is read as `i64` and reinterpreted as `u64`.

`Job::submit` then:

* refuses an empty prompt, a prompt of `max_model_len` tokens or more, and `prompt + max_tokens > max_model_len` (OpenAI-style messages); without `max_tokens` the limit is the remaining context, `max_model_len - prompt`;
* admits `n` requests, then submits one engine request per choice: `RequestKind::Generate { params, max_tokens, min_tokens, stop_tokens: stop_token_ids, ignore_eos, logprobs }`, with choice `i` seeded `seed + i` (wrapping) when a seed is given;
* attaches a fresh `guided::Guided` constraint per choice when a grammar was requested;
* gives each choice a sink `!aborted[i] && tx.send((i, event)).is_ok()`: setting the choice's abort flag, or dropping the receiver, aborts it at the next token.

Non-streamed (`Job::collect`): events are folded per choice; a stop-string match sets the abort flag and finishes that choice with `stop`; the first `Event::Error` aborts all choices and fails the request with 400. Reasoning text of each choice is trimmed of leading/trailing newlines at the end. `usage` counts prompt tokens once and completion tokens over all choices.

Streamed (`stream`): a spawned tokio task reads the events and writes SSE chunks into a bounded channel (64 events) that backs the response body. If the client goes away, the send fails, the task sets every abort flag and ends, and the engine drops the requests at their next token. Order per choice: an initial chunk (`role: assistant` for chat, the echoed prompt for completions with `echo`), content/reasoning deltas, at the end a `tool_calls` delta if any, then a chunk with `finish_reason`; after all choices the usage chunk (with `include_usage`) and `[DONE]`. Logprobs of tokens that produced no text are carried over to the next chunk of that choice.

### The text pipeline

`output::TextPipeline` per choice chains the [bellows-chat](../bellows-chat/index.md) helpers in this order:

1. `Detokenizer` (with `skip_special_tokens`),
2. `StopMatcher` (the request's `stop` strings; they therefore also apply inside reasoning). Text of the first `min_tokens` tokens skips it, so stop strings are only looked for after that many tokens, as in vLLM,
3. `ReasoningStream` when `ServerOptions::reasoning_parser` is set (chat only),
4. `ToolStream` when tool calls are parsed (chat, `tools` given, `tool_choice` `"auto"` or absent, `tool_parser` true), built with the request's `tools` so Qwen3-Coder XML parameters are typed by their schemas.

`finish()` flushes each stage in the same order and returns the remaining delta and the parsed tool calls. Completions use stages 1-2 only.

### Chat specifics

* `messages` must be a non-empty list of objects with a `role`. Content given as a list of parts is flattened to text (parts joined with `\n`) for text-only models; with `ServerOptions::vision`, a message that contains `image_url`/`image` parts keeps its list (the template renders the image placeholder), and only `text`, `image_url`, `image` parts are allowed.
* The template is rendered with `tools` (only a non-empty list), `add_generation_prompt` (default: the opposite of `continue_final_message`; both true is a 400) and `chat_template_kwargs`. With `continue_final_message` the render is cut right after the last message's content (searched from the end, exact then trimmed).
* The prompt is encoded **without** special tokens (the template writes them).
* Images: every `image_url`/`image` URL must be a base64 `data:` URL; it is decoded with `quench-image` (PNG, JPEG, GIF, WebP), preprocessed for the vision tower, and each placeholder token in the prompt is expanded to as many copies as the image has embeddings. The placeholder count must equal the image count.
* With `tools` and `tool_choice` `"auto"` (or absent) but `tool_parser` false: 400 (`"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`).

### Completions specifics

`prompt` may be a string, a one-string list, or a list of token ids (used as given). Strings are encoded with `add_special_tokens` (default true). `echo` prepends the prompt text (decoded with `skip_special_tokens`); `echo` together with logprobs is refused.

## Structured output

`guided::requested(body)` picks at most one grammar, in this order:

1. `response_format`: `{"type": "text"}` or absent type: none; `json_object`: `Grammar::any_object()`; `json_schema`: `Grammar::json_schema(json_schema.schema)`; other types: 400.
2. `guided_json`, else `structured_outputs.json`: a schema (an object, or its JSON text in a string).
3. `guided_choice`, else `structured_outputs.choice`: a list of strings -> `Grammar::choice`.
4. `guided_regex` / `structured_outputs.regex` and `guided_grammar` / `structured_outputs.grammar`: 400 (not supported).

A forcing `tool_choice` (chat) **replaces** that grammar:

* `{"type": "function", "function": {"name": N}}`: the output must be tool `N`'s `parameters` schema (default `{"type": "object"}`); the result becomes one call to `N` with the output text as arguments; finish reason `stop`.
* `"required"`: the output must be a non-empty JSON array of `{"name": <const tool name>, "parameters": <that tool's schema>}` objects (an `anyOf` over the tools); each element becomes a call; finish reason `tool_calls`.

The grammar is enforced by `guided::Guided`, a `bellows_engine::Constraint` over a `guided::Vocab` (the bytes of every token id up to `vocab_size + 4096`, special tokens empty), built once per server. Mechanism and limits: [bellows-guide internals](../bellows-guide/internals.md#how-the-matcher-masks-logits). With a reasoning parser, the constraint waits for the `</think>` special token (when the tokenizer has one) unless the rendered prompt already ends with `</think>` (Qwen3 with thinking off).

## Reasoning budget

With `--reasoning-budget N`, every chat choice gets a `budget::Limited` constraint, wrapping the `Guided` one when there is one. Where the block stands at the start comes from the rendered prompt (`Start::of`: inside when its last `<think>` follows its last `</think>`); outside, the first output token decides (a `<think>` token opens it). Inside the block each token counts; at N the constraint's `forced()` returns the budget message's tokens and then `</think>`, one per step, and from there the model writes its answer. A `</think>` the model writes itself ends the count. The wrapped constraint sees every token (it waits for `</think>` as before) and rules outside the forced stretch. The same `Start::of` makes the `qwen3` parser start inside the block when the prompt opened it.

## Pooling endpoints

* `/v1/embeddings` (`Task::Embed`): each input (string, list of strings, token ids, or list of token-id lists) becomes one `RequestKind::Embed` request; strings are encoded with special tokens; every input must have 1 to `max_model_len` tokens. The returned hidden state is truncated to `dimensions` (if given) and L2-normalised; `encoding_format: base64` gives little-endian f32 bytes in standard base64.
* `/rerank` and `/score` (`Task::Classify`): each (query, document) pair is encoded with `Tokenizer::encode_pair`; `truncate_prompt_tokens` cuts the end of the pair but keeps its last (closing) token; pairs over `max_model_len` are refused. The classifier output must have exactly one label; the score is its sigmoid. Rerank results are sorted by score (ties by index); `top_n` and `return_documents` (default true) apply.

## Metrics and ids

`/metrics` renders Prometheus text (`text/plain; version=0.0.4`) from `EngineHandle::stats()` (the snapshot after the engine's last step) with vLLM's metric names and a `model_name="<served_model_name>"` label: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc` and `vllm:kv_cache_usage_perc` (both `blocks_used / blocks_total`), `vllm:prompt_tokens_total`, `vllm:generation_tokens_total`, `vllm:num_preemptions_total`, `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total`, `vllm:spec_decode_num_draft_tokens_total` and `vllm:spec_decode_num_accepted_tokens_total` (`draft_tokens`, `accepted_tokens`), `vllm:request_success_total` (the server's own counter of finished choices / inputs / pairs, one series per `finished_reason` label, `stop` and `length`; an `n: 4` request adds 4, as vLLM v1 counts each child request), `bellows:engine_steps_total`, `bellows:kv_blocks_total`.

Response ids are `{prefix}-{created:x}{counter:06x}` with prefixes `chatcmpl`, `cmpl`, `embd`, `rerank`, `score`: unique per server process (creation time in hex plus a per-server counter). Tool-call ids come from the same counter (`chatcmpl-tool-{created:x}{counter:06x}`), so they are unique per server process too.

## Private types (not public API)

| Module | Items | Role |
|---|---|---|
| `api` | `ApiError` (`bad`, `internal`, `unavailable`, `into_response`), `ApiResult<T>`, `json_response`, `Fields` (typed field access producing 400s), `Generation` (+`parse`), `MAX_LOGPROBS = 20` | request parsing and error responses |
| `guided` | `Vocab`, `Guided`, `Forced` (`Named(String)`, `Required`), `requested`, `tool_choice`, `forced_calls` | structured output |
| `output` | `Delta { reasoning, content }` (+`is_empty`), `TextPipeline` (+`new`, `stopped`, `push`, `finish`) | per-choice text pipeline |
| `handlers` | `Kind`, `Handler` (implements `quench_http::endpoint::Endpoint`), the endpoint functions, `BODY_LIMIT` | routes |

To change any of this behaviour from outside, wrap the `Router` returned by `router` (middleware, `mount`) or put your own routes in front of it; the handlers themselves cannot be reused individually.
