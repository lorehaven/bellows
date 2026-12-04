---
title: Usage
parent: bellows-server
grand_parent: Crates
nav_order: 1
---

How to put a model behind the OpenAI-compatible API from Rust. For the HTTP side (what to send, what comes back) see the [HTTP API reference](../../server/index.md). For a ready-made server use `bellows serve` ([the command-line tool](../../cli/bellows/index.md)); the examples below show what it does and how to do the same in your own binary.

## 1. Serve a model on the GPU

Goal: the minimum `bellows serve` does for a chat model: load, spawn the engine, build `Server`, serve.

```rust
use std::net::SocketAddr;
use std::sync::Arc;
use bellows_chat::template::ChatTemplate;
use bellows_engine::{Engine, EngineHandle, HandleOptions};
use bellows_model::dense::DenseModel;
use bellows_server::{GenerationDefaults, Server, ServerOptions, Task};
use bellows_tokenizer::Tokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = bellows_model::resolve("Qwen/Qwen3-1.7B")?;            // a path or an HF cache id
    let ctx = bellows_vk::Context::with_options(Default::default())?;
    let model = DenseModel::load(&ctx, &dir, options /* bellows_model::ModelOptions */)?;
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json"))?;
    let template = ChatTemplate::from_model_dir(&dir)?;
    let defaults = GenerationDefaults::from_model_dir(&dir);

    let mut eos = model.config.eos_tokens.clone();                    // model EOS + generation_config EOS
    eos.extend(defaults.eos.iter().filter(|t| !model.config.eos_tokens.contains(t)));
    let max_model_len = model.options.max_model_len;

    let engine = EngineHandle::spawn_with(
        Engine::new(model, eos.clone()),
        HandleOptions { max_pending: 1024, on_fatal: Some(Box::new(|why| {
            eprintln!("exiting: {why}");
            std::process::exit(70);
        })) },
    );
    let options = ServerOptions {
        served_model_name: "qwen".into(),
        root: dir.display().to_string(),
        task: Task::Generate,
        tool_parser: true,              // hermes tool calls with tool_choice "auto"
        reasoning_parser: Some(false),  // qwen3-style <think>
        max_model_len,
        eos,
        vision: None,
        max_images: None,
    };
    let server = Arc::new(Server::new(engine, tokenizer, template, defaults, options));
    let addr: SocketAddr = "0.0.0.0:8000".parse()?;
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?
        .block_on(bellows_server::serve(server, addr))?;
    Ok(())
}
```

Effect: `serve` binds the address and answers until SIGINT/SIGTERM. The engine runs on its own thread; HTTP handlers run on tokio.

Pitfalls:

* Use the **same** EOS list for `Engine::new` and `ServerOptions::eos`, and the model's `max_model_len` for `ServerOptions::max_model_len` (see [Configuration](configuration.md#serveroptions)).
* `ServerOptions` has no `Default`; every field is required.
* Without `on_fatal`, a lost GPU leaves a process whose `/health` answers 503 and whose generation routes answer 503; nothing restarts it.

*Unverified:* not run (it needs a GPU and model files, which this documentation pass does not load). The calls match `crates/bellows/src/main.rs`, which also handles quantization, KV dtype, vision, device selection and memory limits; `ModelOptions` and `Context` options are documented with [bellows-model](../bellows-model/index.md) and [bellows-vk](../bellows-vk/index.md).

## 2. Serve a test model on an ephemeral port

Goal: run the HTTP API in tests without a GPU, on a port the OS picks, and stop it on demand.

```rust
use std::sync::Arc;
use bellows_engine::{Engine, EngineHandle};
use bellows_server::{GenerationDefaults, Server, ServerOptions, Task};

let engine = EngineHandle::spawn(Engine::new(scripted_model, [EOS]));   // any bellows_engine::Model
let server = Arc::new(Server::new(engine, tokenizer, template, GenerationDefaults::default(), ServerOptions {
    served_model_name: "qwen".into(),
    root: "/models/qwen".into(),
    task: Task::Generate,
    tool_parser: true,
    reasoning_parser: Some(false),
    max_model_len: 512,
    eos: vec![EOS],
    vision: None,
    max_images: None,
}));
let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))?;
let addr = listener.local_addr()?;
let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
runtime.spawn(bellows_server::serve_on(server, listener, async { let _ = stop_rx.await; }));
// ... send HTTP requests to `addr` ...
let _ = stop_tx.send(());                                              // graceful stop
```

Effect: this is how `crates/bellows-server/tests/server.rs` runs (it passes `std::future::pending()` and lets the runtime drop at the end). The test's `Scripted` model emits a scripted token sequence then EOS, through a simulated paged cache.

Pitfall: `max_model_len` must not exceed the fake model's `max_model_len()`, or long prompts pass the server's check and fail in the engine with a different error text.

## 3. Sampling defaults from `generation_config.json`

```rust
use bellows_server::GenerationDefaults;

let d = GenerationDefaults::from_model_dir(&dir);
println!("temperature {} top_p {} top_k {} min_p {}", d.params.temperature, d.params.top_p, d.params.top_k, d.params.min_p);
// A file with {"do_sample": false, "temperature": 0.6} gives temperature 0.0 (greedy).
```

Effect: every generation request starts from `d.params`; fields in the request override them. A missing or unreadable file gives vLLM's neutral defaults. Pass `GenerationDefaults::default()` to ignore the file (`bellows serve --generation-config vllm`).

## 4. Serve under a path prefix, next to other routes

Goal: expose the API at `/llm/v1/...` inside an existing `quench-http` application.

```rust
use std::sync::Arc;
use quench_http::prelude::*;

let api = Arc::new(bellows_server::router(server.clone()));
let app = mount("/llm", api);                                       // /llm/v1/chat/completions -> /v1/chat/completions
serve_http(app, Arc::new(Container::default()), addr).await?;
```

Effect: `router` returns a plain `quench_http` `Router`, so it composes with `mount`, middleware (`wrap`) and other endpoints like any `quench-http` app (see `quench-http` in the Quench book).

*Unverified:* not run; signatures checked against `quench-http` 0.1.19 (`mount(prefix, Arc<dyn Endpoint>) -> Arc<dyn Endpoint>`, `serve_http(Arc<dyn Endpoint>, Arc<Container>, SocketAddr)`).

## 5. Embeddings and cross-encoder servers

```rust
// An embedding model: a DenseModel loaded for pooling, Task::Embed.
let options = ServerOptions { task: Task::Embed, tool_parser: false, reasoning_parser: None, ..chat_options };
let server = Server::new(engine, tokenizer, None, GenerationDefaults::default(), options);

// A cross-encoder (bge-reranker): an EncoderModel, no EOS, no template, Task::Classify.
let engine = EngineHandle::spawn_with(Engine::new(encoder, Vec::new()), handle_options);
let options = ServerOptions { task: Task::Classify, eos: Vec::new(), vision: None, max_images: None, ..options };
```

Effect: `Task` decides which routes do work: `Embed` serves `/v1/embeddings` (last-token hidden state, L2-normalised), `Classify` serves `/rerank` and `/score` (sigmoid of a one-label classifier). Chat and completions answer 400 for those tasks.

Pitfall: for pooling models the engine computes each input whole when the model is not causal; `bellows serve` raises the batch budget to at least `max_model_len` so no input is refused for being longer than one pass.

*Unverified:* fragments (struct-update syntax over an existing `options` value); the embedding path is covered by the `embeddings` test in `tests/server.rs`.

## 6. Health, back-pressure and a lost GPU

Goal: understand what clients see under load and after a GPU failure, and react in the embedding program.

```rust
// Under load: when `max_pending` requests are in flight, new requests get
// 503 {"error": {"message": "the server is busy (N requests pending); retry later", ...}}.
let busy = !server.engine.has_room(1);

// After a lost device: the engine thread has exited.
if server.engine.stopped() {
    // /health and /ping answer 503 "the engine has stopped (GPU error)";
    // generation, embedding and scoring routes answer 503 too.
}
```

Effect: the server never queues without bound and never hangs on a dead device; supervisors can watch `/health`, and an `on_fatal` hook can exit the process so it is restarted (`bellows serve` exits with status 70).
