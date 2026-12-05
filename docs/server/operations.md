---
title: Operations
parent: HTTP API
nav_order: 2
---

Running `bellows serve` as a service: what it prints, when it is ready, how it stops, what it exports, and how it fails.

## Startup

1. The model is resolved and loaded; the load line is printed (`bellows: loaded <path> (<n> layers) on <GPU> in <s>s: <blocks> KV blocks of <size> tokens, <GiB> GiB on the device`).
2. With `--generation-config auto` the sampling defaults read from `generation_config.json` are printed.
3. The port is bound and three lines follow:

```text
INFO:     Started server process [2394211]
bellows: serving Qwen/Qwen2.5-0.5B-Instruct (Generate) on http://0.0.0.0:8417
INFO:     Application startup complete.
```

The `INFO:` lines copy uvicorn's (what `vllm serve` prints), so tools that wait for vLLM's readiness line work unchanged. Loading a 0.5B model takes about a second; a 27B GGUF about 30 seconds on lorien.

A model that cannot be loaded or does not fit the memory budget stops the process with exit code `1` before the port is bound. See [GPU memory and resource guards](../guides/gpu-memory.md) for the checks.

## Readiness and liveness

`GET /health` (and `GET /ping`) answers `200` with an empty body while the engine runs. Use it for both probes. After a GPU failure it answers `503` until the process exits.

## Shutdown

`SIGTERM` or `SIGINT` stops the server: it prints `bellows: stopped` and exits `0`. New connections are no longer served, and requests already running (streams included) run to their end first (checked: bellows-server test `shutdown_lets_a_running_stream_finish`). A long generation can outlast a supervisor's grace period (Kubernetes: 30 s by default), after which the process is killed; set `terminationGracePeriodSeconds` to cover your longest `max_tokens` if that matters.

## Metrics

`GET /metrics` serves Prometheus text format 0.0.4 with vLLM's metric names, each sample labelled `model_name="<served model name>"`:

| Metric | Type | Meaning |
|---|---|---|
| `vllm:num_requests_running` | gauge | Requests being computed. |
| `vllm:num_requests_waiting` | gauge | Requests waiting to be scheduled. |
| `vllm:gpu_cache_usage_perc` | gauge | KV-cache blocks in use, as a fraction (1 = full). |
| `vllm:kv_cache_usage_perc` | gauge | The same value under vLLM's newer name. |
| `vllm:prompt_tokens_total` | counter | Prompt tokens processed. |
| `vllm:generation_tokens_total` | counter | Tokens generated. |
| `vllm:num_preemptions_total` | counter | Sequences preempted. |
| `vllm:prefix_cache_queries_total` | counter | Prompt tokens looked up in the prefix cache. |
| `vllm:prefix_cache_hits_total` | counter | Prompt tokens found in the prefix cache. |
| `vllm:request_success_total` | counter | Requests finished, counted per choice, with a `finished_reason` label (`stop` or `length`) as vLLM. |
| `vllm:spec_decode_num_draft_tokens_total` | counter | Draft tokens proposed (speculative decoding). |
| `vllm:spec_decode_num_accepted_tokens_total` | counter | Draft tokens accepted. |
| `bellows:engine_steps_total` | counter | Engine steps (forward passes). |
| `bellows:kv_blocks_total` | gauge | KV-cache blocks. |

## Limits

| Limit | Value | Response when exceeded |
|---|---|---|
| Request body | 64 MiB | `413` `the request body is over 64 MiB` |
| Pending requests (queued + running) | `--max-pending-requests` (1024; 0 = none) | `503` `the server is busy (<n> requests pending); retry later` |
| Prompt length | below `--max-model-len` | `400` `This model's maximum context length is <n> tokens. However, your request has <m> input tokens.` |
| Prompt + `max_tokens` | `--max-model-len` | `400` `... However, you requested <t> tokens (<p> in the input, <n> for the completion). ...` |
| Choices per request (`n`) | 1 to 16 | `400` `n must be between 1 and 16` |
| Logprobs per token | 20 | `400` `at most 20 logprobs per token` |
| Images per prompt | `--limit-mm-per-prompt` | `400` `At most <n> image(s) may be provided in one prompt.` |

A request with `n` choices counts as `n` pending requests; an embedding, rerank or score request counts one per input or pair.

## Failure modes

| Failure | What happens |
|---|---|
| The GPU hangs (a submission runs past `--gpu-timeout`, 60 s) or the device is lost | The engine fails every running and waiting request, `/health` and new requests answer `503` (`the engine has stopped (GPU error)`), and the process exits with code `70` so the supervisor restarts it. |
| The driver resets the GPU ring (amdgpu does this for submissions running a few seconds) | Seen as a lost device, as above. Long prefills are split into several submissions so normal work stays under the driver's limit; see [GPU memory and resource guards](../guides/gpu-memory.md). |
| The client disconnects during a stream | The request's sequences are aborted and their KV blocks freed. |
| The engine reports an error for one request | Non-streamed: `400` (the request's fault), `500` (a forward pass failed) or `503` (the GPU is gone) with the message. Streamed: an event `data: {"error": {"message": ..., "type": ..., "code": ...}}` with the same status, the other choices are aborted, then the usage chunk (when asked for) and `data: [DONE]`. |
| Another process takes device memory while serving | Bellows allocates its device memory (weights, workspace, KV cache) at load and does not grow afterwards, so it is not affected; the other process sees that memory as used. |

## Logging

Bellows prints its load, startup and shutdown lines and errors on standard error. It does not log requests (`--disable-log-requests` is accepted and has nothing to turn off).
