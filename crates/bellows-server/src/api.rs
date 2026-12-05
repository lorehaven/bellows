//! `OpenAI` request fields shared by the endpoints, and error responses.

use bellows_engine::SamplingParams;
use quench_http::prelude::*;
use quench_serde::{Map, Value, json};

use crate::Server;

/// An error response in `OpenAI`'s shape.
#[derive(Debug)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
}

impl ApiError {
    pub fn bad(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
        }
    }

    /// The status for an engine error: 400 for the request's fault, 500 for a failed forward
    /// pass, 503 once the engine has stopped.
    pub fn engine(kind: bellows_engine::ErrorKind, message: impl Into<String>) -> Self {
        match kind {
            bellows_engine::ErrorKind::Request => Self::bad(message),
            bellows_engine::ErrorKind::Internal => Self::internal(message),
            bellows_engine::ErrorKind::Unavailable => Self::unavailable(message),
        }
    }

    /// 503: the server cannot take the request now (queue full, GPU gone).
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: 503,
            message: message.into(),
        }
    }

    /// `OpenAI`'s error type name for the status.
    pub fn kind(&self) -> &'static str {
        match self.status {
            400 | 413 => "BadRequestError",
            404 => "NotFoundError",
            503 => "ServiceUnavailableError",
            _ => "InternalServerError",
        }
    }

    pub fn into_response(self) -> Response {
        let kind = self.kind();
        let body = json!({
            "error": {"message": self.message, "type": kind, "param": null, "code": self.status},
            "object": "error",
            "message": self.message,
            "type": kind,
            "code": self.status,
        });
        json_response(self.status, &body)
    }
}

pub fn json_response(status: u16, value: &Value) -> Response {
    let status =
        http::StatusCode::from_u16(status).unwrap_or(http::StatusCode::INTERNAL_SERVER_ERROR);
    Response::text(status, quench_serde::json::to_string(value))
        .header("content-type", "application/json")
}

pub type ApiResult<T> = Result<T, ApiError>;

/// Field access with type checks that produce 400s.
pub struct Fields<'a>(pub &'a Value);

impl Fields<'_> {
    fn present(&self, key: &str) -> Option<&Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }

    pub fn f32(&self, key: &str) -> ApiResult<Option<f32>> {
        match self.present(key) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .map(|x| Some(x as f32))
                .ok_or_else(|| ApiError::bad(format!("`{key}` must be a number"))),
        }
    }

    pub fn u64(&self, key: &str) -> ApiResult<Option<u64>> {
        match self.present(key) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .or_else(|| {
                    v.as_f64()
                        .filter(|x| *x >= 0.0 && x.fract() == 0.0)
                        .map(|x| x as u64)
                })
                .map(Some)
                .ok_or_else(|| ApiError::bad(format!("`{key}` must be a non-negative integer"))),
        }
    }

    /// An integer that may be negative (`top_k: -1` means off in vLLM).
    pub fn i64(&self, key: &str) -> ApiResult<Option<i64>> {
        match self.present(key) {
            None => Ok(None),
            Some(v) => v
                .as_i64()
                .map(Some)
                .ok_or_else(|| ApiError::bad(format!("`{key}` must be an integer"))),
        }
    }

    pub fn bool(&self, key: &str) -> ApiResult<Option<bool>> {
        match self.present(key) {
            None => Ok(None),
            Some(v) => v
                .as_bool()
                .map(Some)
                .ok_or_else(|| ApiError::bad(format!("`{key}` must be a boolean"))),
        }
    }

    pub fn str(&self, key: &str) -> ApiResult<Option<&str>> {
        match self.present(key) {
            None => Ok(None),
            Some(v) => v
                .as_str()
                .map(Some)
                .ok_or_else(|| ApiError::bad(format!("`{key}` must be a string"))),
        }
    }

    pub fn object(&self, key: &str) -> ApiResult<Option<&Map>> {
        match self.present(key) {
            None => Ok(None),
            Some(v) => v
                .as_object()
                .map(Some)
                .ok_or_else(|| ApiError::bad(format!("`{key}` must be an object"))),
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.present(key)
    }
}

/// The generation fields of chat and completion requests.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // the request's on/off fields
pub struct Generation {
    /// Preprocessed images of the prompt, in order (chat `image_url` parts).
    pub images: Vec<bellows_model::vision::VisionInput>,
    pub params: SamplingParams,
    pub max_tokens: Option<usize>,
    pub min_tokens: usize,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    pub n: usize,
    pub stream: bool,
    pub include_usage: bool,
    /// Logprobs with this many alternatives per token: chat `logprobs: true` +
    /// `top_logprobs`, or completions `logprobs: <n>`.
    pub logprobs: Option<usize>,
    /// Structured output.
    pub guide: Option<std::sync::Arc<bellows_guide::Grammar>>,
    /// Guided output starts after this token (the end of a reasoning block).
    pub guide_after: Option<u32>,
    /// Where the reasoning block stands at the end of the prompt, when the server caps
    /// reasoning (`--reasoning-budget`, chat only).
    pub thinking: Option<crate::budget::Start>,
}

/// vLLM's default `--max-logprobs`.
pub const MAX_LOGPROBS: usize = 20;

impl Generation {
    #[allow(clippy::too_many_lines)]
    pub fn parse(server: &Server, body: &Value) -> ApiResult<Self> {
        let f = Fields(body);
        if let Some(model) = f.str("model")?
            && model != server.options.served_model_name
            && model != server.options.root
        {
            return Err(ApiError {
                status: 404,
                message: format!("The model `{model}` does not exist."),
            });
        }
        let mut params = server.defaults.params.clone();
        if let Some(t) = f.f32("temperature")? {
            params.temperature = t;
        }
        if let Some(p) = f.f32("top_p")? {
            params.top_p = p;
        }
        if let Some(k) = f.i64("top_k")? {
            params.top_k = usize::try_from(k).unwrap_or(0); // -1: off
        }
        if let Some(p) = f.f32("min_p")? {
            params.min_p = p;
        }
        if let Some(p) = f.f32("repetition_penalty")? {
            params.repetition_penalty = p;
        }
        if let Some(p) = f.f32("presence_penalty")? {
            params.presence_penalty = p;
        }
        if let Some(p) = f.f32("frequency_penalty")? {
            params.frequency_penalty = p;
        }
        params.seed = f.i64("seed")?.map(|s| s as u64);
        if params.temperature < 0.0 {
            return Err(ApiError::bad("temperature must be non-negative"));
        }
        if !(params.top_p > 0.0 && params.top_p <= 1.0) {
            return Err(ApiError::bad("top_p must be in (0, 1]"));
        }
        if !(0.0..=1.0).contains(&params.min_p) {
            return Err(ApiError::bad("min_p must be in [0, 1]"));
        }
        if params.repetition_penalty <= 0.0 {
            return Err(ApiError::bad("repetition_penalty must be positive"));
        }
        let max_tokens = f
            .u64("max_completion_tokens")?
            .or(f.u64("max_tokens")?)
            .map(|n| n as usize);
        if max_tokens == Some(0) {
            return Err(ApiError::bad("max_tokens must be at least 1"));
        }
        let stop = match f.get("stop") {
            None => Vec::new(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(list)) => list
                .iter()
                .map(|s| {
                    s.as_str()
                        .map(String::from)
                        .ok_or_else(|| ApiError::bad("`stop` must be strings"))
                })
                .collect::<ApiResult<_>>()?,
            Some(_) => {
                return Err(ApiError::bad(
                    "`stop` must be a string or a list of strings",
                ));
            }
        };
        let stop_token_ids = match f.get("stop_token_ids") {
            None => Vec::new(),
            Some(Value::Array(list)) => list
                .iter()
                .map(|t| {
                    t.as_u64()
                        .map(|n| n as u32)
                        .ok_or_else(|| ApiError::bad("`stop_token_ids` must be integers"))
                })
                .collect::<ApiResult<_>>()?,
            Some(_) => return Err(ApiError::bad("`stop_token_ids` must be a list")),
        };
        let n = f.u64("n")?.unwrap_or(1) as usize;
        if n == 0 || n > 16 {
            return Err(ApiError::bad("n must be between 1 and 16"));
        }
        let top = f.u64("top_logprobs")?.map(|n| n as usize);
        let logprobs = match f.get("logprobs") {
            None | Some(Value::Bool(false)) => {
                if top.is_some_and(|n| n > 0) {
                    return Err(ApiError::bad("top_logprobs needs logprobs to be true"));
                }
                None
            }
            Some(Value::Bool(true)) => Some(top.unwrap_or(0)),
            Some(v) if v.is_number() => f.u64("logprobs")?.map(|n| n as usize),
            Some(_) => {
                return Err(ApiError::bad(
                    "`logprobs` must be a boolean (chat) or an integer (completions)",
                ));
            }
        };
        if logprobs.is_some_and(|n| n > MAX_LOGPROBS) {
            return Err(ApiError::bad(format!(
                "at most {MAX_LOGPROBS} logprobs per token"
            )));
        }
        let guide = crate::guided::requested(body)?;
        let include_usage = f
            .object("stream_options")?
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(Self {
            images: Vec::new(),
            params,
            max_tokens,
            min_tokens: f.u64("min_tokens")?.unwrap_or(0) as usize,
            stop,
            stop_token_ids,
            ignore_eos: f.bool("ignore_eos")?.unwrap_or(false),
            skip_special_tokens: f.bool("skip_special_tokens")?.unwrap_or(true),
            n,
            stream: f.bool("stream")?.unwrap_or(false),
            include_usage,
            logprobs,
            guide,
            guide_after: None,
            thinking: None,
        })
    }
}
