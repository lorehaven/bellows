---
title: Errors
parent: bellows-engine
grand_parent: Crates
nav_order: 4
---

The engine has no error type. Problems reach a request as `Event::Error(ErrorKind, String)` through its sink (final: no `Finished` follows), and reach the submitter as `Err(String)` from `EngineHandle::submit`. The [`ErrorKind`](api.md#errorkind) says whose fault it is: `Request` (bellows-server answers 400), `Internal` (a forward pass failed, 500) or `Unavailable` (the engine has stopped, 503). Every text, verbatim (with the kind of each):

| Text | Kind | Sent by | When |
|---|---|---|---|
| `the prompt is empty` | `Request` | `Engine::add` | `prompt` has no tokens |
| `the prompt has {N} tokens; this model allows {L}` | `Request` | `Engine::add` | `N > L`; `L = max_model_len - 1` for generation, `min(max_model_len, max_batch_tokens)` for embedding on a non-causal model, `max_model_len` for other embedding |
| `token {T} is outside the vocabulary` | `Request` | `Engine::add` | the first prompt id `>= vocab_size()` |
| `the request can grow to {N} tokens ({B} KV blocks); the cache has {T} blocks` | `Request` | `Engine::add` | the longest the sequence can get (`min(prompt + max_tokens, max_model_len)`, or the prompt for embeddings) needs more blocks than the whole pool; such a request could only stall |
| `sampling failed (the sampler panicked)` | `Internal` | `Engine::step` | a sampling thread panicked (a sampler or `Constraint` bug): every sequence of that thread's chunk fails |
| the `prepare_images` error text, for example `this model takes no images` | `Request` | `Engine::add` | the request has images and the model refuses or fails to place them |
| `the request does not fit in the KV cache` | `Request` | `Engine::step` | nothing is running, nothing could be scheduled, and the first waiting request needs more blocks than the pool has (for `min(prompt length, max_batch_tokens)` tokens) |
| `forward pass failed: {e}` | `Internal`, or `Unavailable` when `Model::device_lost()` | `Engine::step` | `Model::forward` returned `Err(e)`; every sequence in that batch gets it and is removed |
| `the GPU is unusable: {e}` | `Unavailable` | `Engine::step` (stop) | after a failed forward, `Model::device_lost()` is true: every running and waiting request gets it |
| the same `the GPU is unusable: {e}` | `Unavailable` | `Engine::add` | any request added after the engine stopped |
| `the engine has stopped` | (an `Err`, not an event) | `EngineHandle::submit` (`Err`) | the engine thread has exited (fatal stop) or was never created. Requests already in the channel at the stop get the `Unavailable` error above instead |

The engine thread itself prints one line to stderr on a fatal stop: `bellows: engine stopped: {why}`.

## Panics

* `logprobs(logits, token, k)` panics when `token` is outside `logits`.
* `BlockAllocator::give_back` and `register` index by block id: an id `>= total` panics. Giving back a block whose count is already 0 fails a `debug_assert!` (debug builds only).
* A `Model::forward` that returns fewer logits or hidden values than the batch asked for makes `step` panic on a slice index.
* A panicking sampling job (for example a panicking `Constraint`) does not take the engine down: the panic is caught at the join (a line on stderr), and every sequence of that job's chunk fails with `sampling failed (the sampler panicked)` (`Internal`).

Errors as seen through HTTP (status codes and OpenAI error bodies) are bellows-server's business; see [bellows-server internals](../bellows-server/internals.md#errors) and the [HTTP API reference](../../server/index.md).
