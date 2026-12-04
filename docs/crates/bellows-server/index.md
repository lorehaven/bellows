---
title: bellows-server
parent: Crates
nav_order: 7
has_children: true
permalink: /crates/bellows-server/
---

`bellows-server` (crate `bellows_server`) is the OpenAI-compatible HTTP server as a library: the vLLM API surface that forge's clients use (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/rerank`, `/score`, `/tokenize`, `/detokenize`, `/v1/models`, `/health`, `/version`, `/metrics`), on `quench-http` and tokio. It ties the other crates together: [bellows-chat](../bellows-chat/index.md) renders prompts and post-processes output, [bellows-guide](../bellows-guide/index.md) enforces structured output, [bellows-engine](../bellows-engine/index.md) runs the requests. It replaces vLLM's API server (`vllm serve`'s FastAPI layer). The `bellows serve` command ([the command-line tool](../../cli/bellows/index.md)) is a thin wrapper that loads a model and calls this crate.

This section documents the **Rust API**. The HTTP API itself (every route, request and response JSON, the OpenAPI document) is in the [HTTP API reference](../../server/index.md).

* Version: `0.1.0`. Edition 2024. MSRV (`rust-version`) 1.90. License MIT.
* No Cargo features. Workspace lints: `unsafe_code = "forbid"`, `missing_debug_implementations = "deny"`; no `unsafe`.
* Public items: `Task`, `ServerOptions`, `GenerationDefaults`, `Server`, `router`, `serve`, `serve_on`. Everything else (request parsing, errors, structured output glue, handlers) is private.
* Reads no environment variables; reads `generation_config.json` only through `GenerationDefaults::from_model_dir`.
* Needs a tokio runtime (multi-thread, with I/O, signal and time drivers) to serve.

## Install

```toml
[dependencies]
bellows-server = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
tokio = { version = "1.53", features = ["rt-multi-thread", "net", "signal", "time", "macros"] }
```

## Dependencies

| Crate | Why |
|---|---|
| [bellows-chat](../bellows-chat/index.md) | chat templates, detokenisation, stop strings, reasoning and tool-call parsing |
| [bellows-core](../bellows-core/index.md) | `ops::l2_normalize` for embeddings |
| [bellows-engine](../bellows-engine/index.md) | `EngineHandle`, requests, events, `SamplingParams`, the `Constraint` trait |
| [bellows-guide](../bellows-guide/index.md) | `Grammar`/`Matcher` for `response_format`, `guided_json`, `guided_choice` and forced tool calls |
| [bellows-model](../bellows-model/index.md) | `vision::{VisionConfig, VisionInput, preprocess}` for image inputs |
| [bellows-tokenizer](../bellows-tokenizer/index.md) | `Tokenizer`: encode prompts and pairs, decode tokens |
| `quench-http` (`default-features = false`, so no TLS) | router, request/response, SSE, `serve_http`/`serve_http_on` |
| `quench-image` | decoding `data:` URL images (PNG, JPEG, GIF, WebP) |
| `quench-serde` | JSON parsing and writing (`Value`, `json!`) |
| `tokio` 1.53 (`rt-multi-thread`, `sync`, `net`, `signal`, `time`, `macros`; no default features) | the runtime `quench-http` runs on; `mpsc` channels between the engine thread and handlers; `TcpListener` for `serve_on` |

Dev-dependency: `quench-serde` (the tests parse JSON responses).

## Where to go next

* [Usage](usage.md): serve a model, serve a test model, sampling defaults, mounting under a prefix, pooling models, health and back-pressure.
* [API reference](api.md): every public item.
* [Configuration](configuration.md): every `ServerOptions` field, `generation_config.json`, fixed limits.
* [Internals](internals.md): request flow, errors and status codes, admission, the text pipeline, streaming and aborts, structured output and forced tool calls, pooling endpoints, metrics.
* [Testing](testing.md)
* [HTTP API reference](../../server/index.md)

## Minimal example

```rust
use std::sync::Arc;
use bellows_server::{GenerationDefaults, Server, ServerOptions, Task};

async fn run(engine: bellows_engine::EngineHandle, tokenizer: bellows_tokenizer::Tokenizer,
             template: Option<bellows_chat::template::ChatTemplate>) -> std::io::Result<()> {
    let options = ServerOptions {
        served_model_name: "my-model".into(),
        root: "/models/my-model".into(),
        task: Task::Generate,
        tool_parser: false,
        reasoning_parser: None,
        max_model_len: 4096,
        eos: vec![151_645],
        vision: None,
        max_images: None,
    };
    let server = Arc::new(Server::new(engine, tokenizer, template, GenerationDefaults::default(), options));
    bellows_server::serve(server, "127.0.0.1:8000".parse().unwrap()).await   // until SIGINT/SIGTERM
}
```

*Unverified:* not run as written; the same construction runs in `tests/server.rs` (with `serve_on`).
