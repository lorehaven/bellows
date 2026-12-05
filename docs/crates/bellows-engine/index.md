---
title: bellows-engine
parent: Crates
nav_order: 3
has_children: true
permalink: /crates/bellows-engine/
---

`bellows-engine` (crate `bellows_engine`) is the serving engine: requests in, tokens out. It does continuous batching over a paged KV cache (a waiting and a running queue, chunked prefill under a token budget, preemption by recompute when blocks run out), keeps an automatic prefix cache, samples with the OpenAI/vLLM parameters, and runs on its own thread behind an [`EngineHandle`](api.md#enginehandle). It is the counterpart of vLLM's scheduler, block manager and sampler. It drives any [`Model`](api.md#model); [bellows-model](../bellows-model/index.md)'s `DenseModel` (decoder LLMs, vision, hybrid DeltaNet) and `EncoderModel` (cross-encoders) are the real ones, and tests use a fake. [bellows-server](../bellows-server/index.md) puts it behind the HTTP API.

* Version: `0.3.0`. Edition 2024. MSRV (`rust-version`) 1.90. License MIT.
* No Cargo features. Workspace lints: `unsafe_code = "forbid"`, `missing_debug_implementations = "deny"` (`HandleOptions` opts out, it holds a closure); no `unsafe`.
* Reads no environment variables and no files. The only output is one stderr line when the engine stops after a lost GPU.
* Threads: the engine thread (`bellows-engine`) per handle, and short-lived scoped threads for sampling inside each step.

## Install

```toml
[dependencies]
bellows-engine = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
```

## Dependencies

| Crate | Why |
|---|---|
| [bellows-core](../bellows-core/index.md) | `ops::argmax` for greedy sampling |
| [bellows-model](../bellows-model/index.md) | `dense::{Batch, BatchOutput, Row, Output, DenseModel}`, `encoder::EncoderModel`, `vision::{ImagePrompt, VisionInput}`: the batch format and the two real models |

No dev-dependencies; `tests/` use the same crates. Through bellows-model the crate transitively depends on [bellows-kernels](../bellows-kernels/index.md), [bellows-vk](../bellows-vk/index.md) and [bellows-tokenizer](../bellows-tokenizer/index.md), even when only a fake model is used.

## Modules

| Module | What it holds |
|---|---|
| crate root | the [`Model`](api.md#model) trait and its impls for `DenseModel` and `EncoderModel`; re-exports |
| [`engine`](api.md#module-engine) | `Engine`, `Request`, `RequestKind`, `Event`, `FinishReason`, `Sink`, `Constraint`, `EngineStats` |
| [`handle`](api.md#module-handle) | `EngineHandle`, `HandleOptions`, `FatalHook` |
| [`sampler`](api.md#module-sampler) | `SamplingParams`, `Sampler`, `Logprob`, `logprobs` |
| [`blocks`](api.md#module-blocks) | `BlockAllocator`, `block_hash` |

## Where to go next

* [Usage](usage.md): a fake model, stepping, the engine thread, aborts, sampling, embeddings, constraints.
* [API reference](api.md): every public item.
* [Configuration](configuration.md): the limits, where they come from, and how `bellows serve` sets them.
* [Errors](errors.md): every error text a request can receive, and the panics.
* [Internals](internals.md): the scheduler (waiting/running, chunked prefill, budget, preemption), the KV block manager and prefix cache, sampling order, constrained sampling, the engine thread, `max_pending`, the fatal stop.
* [Testing](testing.md): the fake-model tests and how to test against the engine.

## Minimal example

```rust
use bellows_engine::{Engine, EngineHandle, Event, Request, RequestKind, SamplingParams};

fn generate<M: bellows_engine::Model + 'static>(model: M, eos: u32, prompt: Vec<u32>) -> Vec<u32> {
    let handle = EngineHandle::spawn(Engine::new(model, [eos]));
    let (tx, rx) = std::sync::mpsc::channel();
    handle
        .submit(Request {
            prompt,
            kind: RequestKind::Generate {
                params: SamplingParams::greedy(),
                max_tokens: 32,
                min_tokens: 0,
                stop_tokens: Vec::new(),
                ignore_eos: false,
                logprobs: None,
            },
            constraint: None,
            images: Vec::new(),
            sink: Box::new(move |e| tx.send(e).is_ok()),
        })
        .expect("engine running");
    let mut out = Vec::new();
    for event in rx {
        match event {
            Event::Token(t) => out.push(t),
            Event::Finished(_) => break,
            Event::Error(_, e) => panic!("{e}"),
            _ => {}
        }
    }
    handle.shutdown();
    out
}
```

Checked in a scratch program with the fake model of [Usage](usage.md#1-a-model-for-tests) (32 tokens, `Length`). The same calls are exercised by `handle_runs_requests_on_a_thread` in `tests/engine.rs`.
