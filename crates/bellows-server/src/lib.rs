//! The OpenAI-compatible HTTP API, shaped like vLLM's so forge's clients need no change:
//!
//! | Route | |
//! |---|---|
//! | `GET /health`, `GET /ping`, `GET /version` | liveness, version |
//! | `GET /v1/models` | the served model |
//! | `POST /v1/chat/completions` | chat (SSE with `stream`), tool calls (hermes and Qwen3-Coder XML), `<think>` reasoning, structured output |
//! | `POST /v1/completions` | raw prompts |
//! | `POST /v1/embeddings` | embedding models (last-token pooling, L2-normalised) |
//! | `POST /rerank`, `/v1/rerank`, `/v2/rerank` | cross-encoders: documents by relevance |
//! | `POST /score`, `/v1/score` | cross-encoders: scores of text pairs |
//! | `POST /tokenize`, `POST /detokenize` | vLLM's helpers |
//! | `GET /metrics` | Prometheus, with vLLM's metric names |
//!
//! The engine runs on its own thread ([`EngineHandle`]); handlers render, tokenize, submit and
//! turn engine events into responses on tokio.

mod api;
pub mod budget;
mod guided;
mod handlers;
mod output;

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bellows_chat::template::ChatTemplate;
use bellows_engine::{EngineHandle, SamplingParams};
use bellows_tokenizer::Tokenizer;
use quench_http::prelude::*;
use quench_serde::Value;

/// What the model is served for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Generate,
    Embed,
    /// A cross-encoder: `/rerank` and `/score`.
    Classify,
}

/// Server options (the `serve` flags that are not engine options).
#[derive(Debug, Clone)]
pub struct ServerOptions {
    /// The name clients use (`model` in requests); `--served-model-name`.
    pub served_model_name: String,
    /// Where the model came from, shown as `root` in `/v1/models`.
    pub root: String,
    pub task: Task,
    /// `--enable-auto-tool-choice` with `--tool-call-parser hermes` (or `qwen3_coder`, `qwen3_xml`).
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
    /// `--reasoning-budget`: reasoning closed for the model after this many tokens (chat).
    pub reasoning_budget: Option<budget::Budget>,
}

/// Sampling defaults from `generation_config.json` (vLLM's `--generation-config auto`).
#[derive(Debug, Clone, Default)]
pub struct GenerationDefaults {
    pub params: SamplingParams,
    /// Extra end-of-sequence ids (`eos_token_id` there may differ from `config.json`).
    pub eos: Vec<u32>,
}

impl GenerationDefaults {
    /// Reads `generation_config.json`; missing file or keys keep vLLM's neutral defaults.
    pub fn from_model_dir(dir: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json")) else {
            return Self::default();
        };
        let Ok(v) = quench_serde::json::parse(&text) else {
            return Self::default();
        };
        let mut params = SamplingParams::default();
        let f = |k: &str| v.get(k).and_then(Value::as_f64).map(|x| x as f32);
        if v.get("do_sample").and_then(Value::as_bool) == Some(false) {
            params.temperature = 0.0;
        } else if let Some(t) = f("temperature") {
            params.temperature = t;
        }
        if let Some(p) = f("top_p") {
            params.top_p = p;
        }
        if let Some(k) = v.get("top_k").and_then(Value::as_u64) {
            params.top_k = k as usize;
        }
        if let Some(p) = f("min_p") {
            params.min_p = p;
        }
        if let Some(p) = f("repetition_penalty") {
            params.repetition_penalty = p;
        }
        let eos = match v.get("eos_token_id") {
            Some(Value::Array(ids)) => ids
                .iter()
                .filter_map(Value::as_u64)
                .map(|n| n as u32)
                .collect(),
            Some(id) => id.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
            None => Vec::new(),
        };
        Self { params, eos }
    }
}

/// Everything a handler needs.
pub struct Server {
    pub engine: EngineHandle,
    pub tokenizer: Tokenizer,
    pub template: Option<ChatTemplate>,
    pub defaults: GenerationDefaults,
    pub options: ServerOptions,
    created: u64,
    counter: AtomicU64,
    /// Finished choices / inputs / pairs, by `finished_reason`: `[stop, length]` (vLLM counts
    /// each of the `n` choices).
    successes: [AtomicU64; 2],
    /// Token bytes for guided decoding, built on first use.
    vocab: std::sync::OnceLock<Arc<guided::Vocab>>,
}

impl std::fmt::Debug for Server {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Server")
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl Server {
    pub fn new(
        engine: EngineHandle,
        tokenizer: Tokenizer,
        template: Option<ChatTemplate>,
        defaults: GenerationDefaults,
        options: ServerOptions,
    ) -> Self {
        Self {
            engine,
            tokenizer,
            template,
            defaults,
            options,
            created: unix_time(),
            counter: AtomicU64::new(0),
            successes: [AtomicU64::new(0), AtomicU64::new(0)],
            vocab: std::sync::OnceLock::new(),
        }
    }

    fn vocab(&self) -> Arc<guided::Vocab> {
        self.vocab
            .get_or_init(|| Arc::new(guided::Vocab::new(&self.tokenizer)))
            .clone()
    }

    /// A fresh response id (`chatcmpl-...`, `cmpl-...`, `embd-...`).
    fn id(&self, prefix: &str) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{:x}{n:06x}", self.created)
    }
}

pub(crate) fn unix_time() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The routes, ready to serve.
pub fn router(server: Arc<Server>) -> Router {
    use handlers::Kind;
    use quench_http::http::Method;
    let mut b = Router::builder();
    let route = move |b: &mut RouterBuilder, method, path: &'static str, kind| {
        b.route(
            method,
            path,
            Arc::new(handlers::Handler {
                server: server.clone(),
                kind,
            }),
        );
    };
    route(&mut b, Method::GET, "/health", Kind::Health);
    route(&mut b, Method::GET, "/ping", Kind::Health);
    route(&mut b, Method::GET, "/version", Kind::Version);
    route(&mut b, Method::GET, "/v1/models", Kind::Models);
    route(&mut b, Method::GET, "/metrics", Kind::Metrics);
    route(&mut b, Method::POST, "/v1/chat/completions", Kind::Chat);
    route(&mut b, Method::POST, "/v1/completions", Kind::Completions);
    route(&mut b, Method::POST, "/v1/embeddings", Kind::Embeddings);
    route(&mut b, Method::POST, "/rerank", Kind::Rerank);
    route(&mut b, Method::POST, "/v1/rerank", Kind::Rerank);
    route(&mut b, Method::POST, "/v2/rerank", Kind::Rerank);
    route(&mut b, Method::POST, "/score", Kind::Score);
    route(&mut b, Method::POST, "/v1/score", Kind::Score);
    route(&mut b, Method::POST, "/tokenize", Kind::Tokenize);
    route(&mut b, Method::POST, "/detokenize", Kind::Detokenize);
    b.finish()
}

/// Serves until SIGTERM/SIGINT.
pub async fn serve(server: Arc<Server>, addr: SocketAddr) -> std::io::Result<()> {
    let container = Arc::new(Container::default());
    serve_http(Arc::new(router(server)), container, addr).await
}

/// Serves on an already-bound listener until `shutdown` resolves (tests).
pub async fn serve_on(
    server: Arc<Server>,
    listener: tokio::net::TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let container = Arc::new(Container::default());
    serve_http_on(Arc::new(router(server)), container, listener, shutdown).await
}
