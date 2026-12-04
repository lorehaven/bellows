# Gap report: command-line tool, HTTP API and guides

> **Fixed 2026-12-04**: item 1 (the route table in `bellows-server/src/lib.rs` lists all 15 routes). Also fixed after the crate reviews: a left-recursive JSON schema crashing the server (now a 400), engine errors all reported as 400 (now 400/500/503 by cause), `qwen3_coder`/`qwen3_xml` tool calls parsed as hermes only (the XML form is parsed now), `min_tokens` differing from vLLM, bellows-vk freeing resources after a GPU timeout and blocking on drop, the pending-request counter leak, and stale doc texts. Each crate's report lists its part.
> * SIGTERM with requests in flight: checked (bellows-server test `shutdown_lets_a_running_stream_finish`): running streams finish, new connections are not served; `server/operations.md` says so.

Pages: `docs/index.md`, `docs/guides/*`, `docs/cli/*`, `docs/server/*` (2026-12-04).

How things were verified: every flag, default, message and exit code was read from `crates/bellows/src/main.rs` and `crates/bellows-server/src/*.rs`. `openapi.yaml` was parsed and checked by script: its 15 path/method pairs equal the router's `route(...)` calls exactly, and all 65 `$ref`s resolve. The examples in `server/api.md` are real responses captured on lorien from `bellows serve` with Qwen/Qwen2.5-0.5B-Instruct (chat, streaming, tool call, JSON schema, completions, tokenize, detokenize, metrics, 404/405/400 errors), Qwen/Qwen3-Embedding-0.6B (embeddings) and BAAI/bge-reranker-v2-m3 (rerank, score); SIGTERM was checked to print `bellows: stopped`. Performance and reference-check numbers are copied from `plan.md`, where they were recorded when measured. Not verified: the Jekyll rendering of the site; anything on ossiriand.

## 1. Stale or wrong statements in the code

| Where | Says | Code |
|---|---|---|
| `bellows-server/src/lib.rs` module doc | Route table without `GET /ping`, `POST /rerank`, `/v1/rerank`, `/v2/rerank`, `/score`, `/v1/score` | `router()` registers all 15 routes. The crate's rustdoc front page is therefore incomplete. |

## 2. Behaviour differences from vLLM worth knowing

* Unknown paths answer `404` with the plain-text body `not found` (quench-http's default); vLLM (FastAPI) answers JSON `{"detail":"Not Found"}`. A wrong method answers `405`. Clients that parse every error body as JSON see a parse error instead.
* `guided_regex`, `guided_grammar` and their `structured_outputs` forms are refused with `400`.
* `/v1/completions` takes one prompt; a list of several strings is refused (vLLM batches them).
* `echo` together with `logprobs` (prompt logprobs) is refused.
* Images only as base64 `data:` URLs; `http(s)` URLs are refused.
* `--disable-log-requests` is accepted and does nothing: bellows never logs requests.

## 3. Not verified

* SIGTERM with requests in flight: whether `quench-http`'s graceful shutdown drains open streams or cuts them was not tested (`operations.md` says so).
* The recurrent-state error example in `guides/gpu-memory.md` is worked out from the 27B figures, not captured.
* Everything on ossiriand (RDNA4): not run there yet. The vLLM speed and output comparison waits for a go-ahead.
* `mistral` model_type and Llama 3.x checkpoints: accepted by the config parser, no checkpoint tested. *2026-12-04:* Llama-3.2-1B-Instruct GGUF now loads (its `rope_freqs` became llama3 rope scaling) and was compared with llama.cpp: identical tokenization, top log-probabilities within 0.06 nats, a long prompt gives the same greedy output (guides/models.md). Safetensors Llama 3.x and `mistral` are still untested.

## 4. Fixed while writing

* `bellows-model` (from the bellows-model gap report): a MoE layer whose expert tensors have different types (possible in GGUF) became a weight of several parts that the MoE kernels read as one, in release builds silently. The loader now refuses it: `layer <l>: expert gate/up tensors of different types (one format per layer is needed)`.
