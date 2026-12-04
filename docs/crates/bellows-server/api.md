---
title: API reference
parent: bellows-server
grand_parent: Crates
nav_order: 2
---

The public Rust API is everything `pub` in `src/lib.rs`: three types (`Task`, `ServerOptions`, `GenerationDefaults`), the shared state `Server`, and three functions (`router`, `serve`, `serve_on`). The modules `api`, `guided`, `handlers` and `output` are private (`mod`, not `pub mod`): their `pub` items (`ApiError`, `Fields`, `Generation`, `MAX_LOGPROBS`, `Guided`, `Vocab`, `Forced`, `TextPipeline`, `Delta`, `Handler`, `Kind`, ...) cannot be named from outside the crate and are described in [Internals](internals.md) only. There are no macros, no feature gates, no `unsafe` and no `#[must_use]` attributes.

The HTTP API that `router` serves (routes, request and response JSON, OpenAPI document) is documented separately: see the [HTTP API reference](../../server/index.md).

## `Task`

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Generate,
    Embed,
    /// A cross-encoder: `/rerank` and `/score`.
    Classify,
}
```

What the model is served for. It decides which routes do work; the others answer 400:

| Task | Working routes (besides health, version, models, metrics, tokenize, detokenize) |
|---|---|
| `Generate` | `/v1/chat/completions`, `/v1/completions` |
| `Embed` | `/v1/embeddings` |
| `Classify` | `/rerank`, `/v1/rerank`, `/v2/rerank`, `/score`, `/v1/score` |

## `ServerOptions`

```rust
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// The name clients use (`model` in requests); `--served-model-name`.
    pub served_model_name: String,
    /// Where the model came from, shown as `root` in `/v1/models`.
    pub root: String,
    pub task: Task,
    /// `--enable-auto-tool-choice` with `--tool-call-parser hermes`.
    pub tool_parser: bool,
    /// `--reasoning-parser`: `<think>` goes to `reasoning_content`. `Some(true)` when the
    /// output starts inside the block (`deepseek_r1`), `Some(false)` for `qwen3`.
    pub reasoning_parser: Option<bool>,
    pub max_model_len: u32,
    /// The ids that end generation (the only tokens allowed after complete guided output).
    pub eos: Vec<u32>,
    /// Image preprocessing, when the model's vision tower is loaded (`image_url` parts).
    pub vision: Option<bellows_model::vision::VisionConfig>,
    /// Most images in one request (`--limit-mm-per-prompt`); None for no limit.
    pub max_images: Option<usize>,
}
```

Server options (the `serve` flags that are not engine options). There is **no `Default` impl**: every field must be given. Each field, what the server does with it, and the value `bellows serve` puts in it are in [Configuration](configuration.md#serveroptions).

## `GenerationDefaults`

```rust
#[derive(Debug, Clone, Default)]
pub struct GenerationDefaults {
    pub params: SamplingParams,
    /// Extra end-of-sequence ids (`eos_token_id` there may differ from `config.json`).
    pub eos: Vec<u32>,
}
```

Sampling defaults from `generation_config.json` (vLLM's `--generation-config auto`). `params` is the starting point of every generation request (request fields override it); `eos` is not used by the server itself: the caller merges it into the engine's EOS list and `ServerOptions::eos` (`bellows serve` does). `Default`: `SamplingParams::default()` (temperature 1, top-p 1, top-k 0, min-p 0, repetition penalty 1, no seed) and no extra EOS ids.

### `GenerationDefaults::from_model_dir`

```rust
pub fn from_model_dir(dir: &Path) -> Self
```

Reads `dir/generation_config.json`. A missing or unparsable file gives `GenerationDefaults::default()`. Keys read:

| Key | Effect |
|---|---|
| `do_sample: false` | `temperature = 0.0` (greedy); `temperature` in the file is then ignored |
| `temperature` | `params.temperature` (when `do_sample` is not `false`) |
| `top_p` | `params.top_p` |
| `top_k` | `params.top_k` (an unsigned integer; other values ignored) |
| `min_p` | `params.min_p` |
| `repetition_penalty` | `params.repetition_penalty` |
| `eos_token_id` | an integer or a list of integers -> `eos` |

Other keys (`presence_penalty`, `frequency_penalty`, `max_new_tokens`, `bos_token_id`, ...) are ignored. Values are not validated here; a request that does not override an invalid default fails the request's own validation (for example `top_p` must be in (0, 1]).

## `Server`

```rust
pub struct Server {
    pub engine: EngineHandle,
    pub tokenizer: Tokenizer,
    pub template: Option<ChatTemplate>,
    pub defaults: GenerationDefaults,
    pub options: ServerOptions,
    /* created: u64, counter: AtomicU64, successes: AtomicU64,
       vocab: OnceLock<Arc<guided::Vocab>> */
}

impl std::fmt::Debug for Server;   // Server { options: .., .. }
```

Everything a handler needs. Shared by all handlers as `Arc<Server>`; `Send + Sync`. Not `Clone`.

| Field | Use |
|---|---|
| `engine` | the [bellows-engine](../bellows-engine/index.md) `EngineHandle` requests are submitted to; its `stopped()` drives `/health` and its `has_room`/`max_pending` the 503 answers |
| `tokenizer` | [bellows-tokenizer](../bellows-tokenizer/index.md) `Tokenizer`: prompt encoding, detokenisation, `/tokenize`, `/detokenize`, logprob token texts, the guided-decoding vocabulary |
| `template` | the [bellows-chat](../bellows-chat/index.md) `ChatTemplate`; `None` makes chat requests (and `/tokenize` with `messages`) fail with 400 `this model has no chat template; use /v1/completions` |
| `defaults` | sampling defaults for every generation request |
| `options` | see [`ServerOptions`](#serveroptions) |

Private state: the creation time (Unix seconds, shown as `created` in `/v1/models` and used in response ids), a response-id counter, the `vllm:request_success_total` counters (by finish reason), and the guided-decoding vocabulary (every token's bytes), built on the first request that asks for structured output.

### `Server::new`

```rust
pub fn new(
    engine: EngineHandle,
    tokenizer: Tokenizer,
    template: Option<ChatTemplate>,
    defaults: GenerationDefaults,
    options: ServerOptions,
) -> Self
```

Stores the parts and records the creation time. No validation: the tokenizer, template, engine and options must belong to the same model (the engine's `max_model_len` and EOS ids should match `options.max_model_len` and `options.eos`; the server checks prompts against `options.max_model_len` and the engine against its model's).

## `router`

```rust
pub fn router(server: Arc<Server>) -> Router
```

The routes, ready to serve: a `quench_http::router::Router` (re-exported in `quench_http::prelude`) with one handler per route, all sharing `server`. It can be served with `quench_http::prelude::serve_http`/`serve_http_on`, mounted under a prefix with `quench_http::prelude::mount`, or wrapped in middleware.

| Method | Path |
|---|---|
| `GET` | `/health`, `/ping`, `/version`, `/v1/models`, `/metrics` |
| `POST` | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` |
| `POST` | `/rerank`, `/v1/rerank`, `/v2/rerank`, `/score`, `/v1/score` |
| `POST` | `/tokenize`, `/detokenize` |

Request and response formats: [HTTP API reference](../../server/index.md).

## `serve`

```rust
pub async fn serve(server: Arc<Server>, addr: SocketAddr) -> std::io::Result<()>
```

Binds `addr` and serves `router(server)` with an empty `quench_http` DI container until SIGINT or SIGTERM (`quench_http::prelude::serve_http`). Must run inside a tokio runtime with I/O, signal and time drivers enabled (`Builder::new_multi_thread().enable_all()`). Errors: the bind error from `tokio::net::TcpListener::bind`; otherwise whatever the `quench-http` server loop returns. On a signal, `quench-http` stops accepting, lets in-flight requests finish for at most 25 s (`DEFAULT_GRACEFUL_TIMEOUT`) and returns `Ok(())`. The engine thread is not stopped by this; drop or `shutdown` the `EngineHandle` afterwards if needed.

## `serve_on`

```rust
pub async fn serve_on(
    server: Arc<Server>,
    listener: tokio::net::TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()>
```

As `serve`, on an already-bound listener, until `shutdown` resolves (`quench_http::prelude::serve_http_on`). Used by `bellows serve` (which binds first so it can print its startup lines, and passes its own SIGTERM/SIGINT future) and by the tests (with `std::future::pending()`).
