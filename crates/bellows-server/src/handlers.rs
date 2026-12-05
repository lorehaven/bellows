//! The endpoints.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bellows_chat::tools::ToolCall;
use bellows_engine::{Event, FinishReason, Logprob, Request as EngineRequest, RequestKind};
use quench_http::http::sse::Event as Sse;
use quench_http::prelude::*;
use quench_serde::{Map, Value, json};
use tokio::sync::mpsc;

use crate::api::{ApiError, ApiResult, Fields, Generation, json_response};
use crate::guided;
use crate::output::{Delta, TextPipeline};
use crate::{Server, Task, unix_time};

/// Largest accepted request body.
const BODY_LIMIT: usize = 64 << 20;

#[derive(Debug, Clone, Copy)]
pub enum Kind {
    Health,
    Version,
    Models,
    Metrics,
    Chat,
    Completions,
    Embeddings,
    Rerank,
    Score,
    Tokenize,
    Detokenize,
}

pub struct Handler {
    pub server: Arc<Server>,
    pub kind: Kind,
}

#[quench_http::async_trait]
impl Endpoint for Handler {
    async fn call(&self, mut req: Request) -> Response {
        let s = &self.server;
        let result = match self.kind {
            Kind::Health if s.engine.stopped() => {
                Err(ApiError::unavailable("the engine has stopped (GPU error)"))
            }
            Kind::Health => Ok(Response::ok()),
            Kind::Version => Ok(json_response(
                200,
                &json!({"version": env!("CARGO_PKG_VERSION")}),
            )),
            Kind::Models => Ok(models(s)),
            Kind::Metrics => Ok(metrics(s)),
            kind => match body(&mut req).await {
                Err(e) => Err(e),
                Ok(body) => match kind {
                    Kind::Chat => chat(s, &body).await,
                    Kind::Completions => completions(s, &body).await,
                    Kind::Embeddings => embeddings(s, &body).await,
                    Kind::Rerank => rerank(s, &body).await,
                    Kind::Score => score(s, &body).await,
                    Kind::Tokenize => tokenize(s, &body),
                    Kind::Detokenize => detokenize(s, &body),
                    _ => unreachable!("GET routes are handled above"),
                },
            },
        };
        result.unwrap_or_else(ApiError::into_response)
    }
}

async fn body(req: &mut Request) -> ApiResult<Value> {
    let bytes = req
        .take_body()
        .collect_limited(BODY_LIMIT)
        .await
        .map_err(|e| match e {
            ExtractError::BodyTooLarge(_) => ApiError {
                status: 413,
                message: format!("the request body is over {} MiB", BODY_LIMIT >> 20),
            },
            e => ApiError::bad(format!("request body: {e}")),
        })?;
    let text =
        std::str::from_utf8(&bytes).map_err(|_| ApiError::bad("request body is not UTF-8"))?;
    let value =
        quench_serde::json::parse(text).map_err(|e| ApiError::bad(format!("invalid JSON: {e}")))?;
    if !value.is_object() {
        return Err(ApiError::bad("the request body must be a JSON object"));
    }
    Ok(value)
}

// ------------------------------------------------------------------------------- info

fn models(s: &Server) -> Response {
    json_response(
        200,
        &json!({
            "object": "list",
            "data": [{
                "id": s.options.served_model_name,
                "object": "model",
                "created": s.created,
                "owned_by": "bellows",
                "root": s.options.root,
                "parent": null,
                "max_model_len": s.options.max_model_len,
                "permission": [],
            }],
        }),
    )
}

/// Counts `n` finished choices (or inputs) for `vllm:request_success_total`.
fn count_success(s: &Server, reason: FinishReason, n: usize) {
    let slot = usize::from(reason == FinishReason::Length);
    s.successes[slot].fetch_add(n as u64, Ordering::Relaxed);
}

// One call per metric: long, but flat.
#[allow(clippy::too_many_lines)]
fn metrics(s: &Server) -> Response {
    let st = s.engine.stats();
    let label = format!(
        "model_name=\"{}\"",
        s.options.served_model_name.replace('"', "'")
    );
    let usage = if st.blocks_total == 0 {
        0.0
    } else {
        f64::from(st.blocks_used) / f64::from(st.blocks_total)
    };
    let mut out = String::new();
    let mut metric = |name: &str, kind: &str, help: &str, value: f64| {
        let _ = writeln!(
            out,
            "# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{{{label}}} {value}"
        );
    };
    metric(
        "vllm:num_requests_running",
        "gauge",
        "Requests being computed.",
        st.running as f64,
    );
    metric(
        "vllm:num_requests_waiting",
        "gauge",
        "Requests waiting to be scheduled.",
        st.waiting as f64,
    );
    metric(
        "vllm:gpu_cache_usage_perc",
        "gauge",
        "KV-cache usage (1 = full).",
        usage,
    );
    metric(
        "vllm:kv_cache_usage_perc",
        "gauge",
        "KV-cache usage (1 = full).",
        usage,
    );
    metric(
        "vllm:prompt_tokens_total",
        "counter",
        "Prompt tokens processed.",
        st.prompt_tokens as f64,
    );
    metric(
        "vllm:generation_tokens_total",
        "counter",
        "Tokens generated.",
        st.generation_tokens as f64,
    );
    metric(
        "vllm:num_preemptions_total",
        "counter",
        "Sequences preempted.",
        st.preemptions as f64,
    );
    metric(
        "vllm:prefix_cache_queries_total",
        "counter",
        "Prompt tokens looked up in the prefix cache.",
        st.prefix_queries as f64,
    );
    metric(
        "vllm:prefix_cache_hits_total",
        "counter",
        "Prompt tokens found in the prefix cache.",
        st.prefix_hits as f64,
    );
    metric(
        "vllm:spec_decode_num_draft_tokens_total",
        "counter",
        "Draft tokens proposed (speculative decoding).",
        st.draft_tokens as f64,
    );
    metric(
        "vllm:spec_decode_num_accepted_tokens_total",
        "counter",
        "Draft tokens accepted.",
        st.accepted_tokens as f64,
    );
    metric(
        "bellows:engine_steps_total",
        "counter",
        "Engine steps.",
        st.steps as f64,
    );
    metric(
        "bellows:kv_blocks_total",
        "gauge",
        "KV-cache blocks.",
        f64::from(st.blocks_total),
    );
    // One series per `finished_reason`, as vLLM.
    let _ = writeln!(
        out,
        "# HELP vllm:request_success_total Requests finished.\n# TYPE vllm:request_success_total counter"
    );
    for (reason, n) in ["stop", "length"].iter().zip(&s.successes) {
        let _ = writeln!(
            out,
            "vllm:request_success_total{{{label},finished_reason=\"{reason}\"}} {}",
            n.load(Ordering::Relaxed)
        );
    }
    Response::text(http::StatusCode::OK, out).header("content-type", "text/plain; version=0.0.4")
}

fn tokenize(s: &Server, body: &Value) -> ApiResult<Response> {
    let f = Fields(body);
    let tokens = if let Some(messages) = f.get("messages") {
        let add_generation_prompt = f.bool("add_generation_prompt")?.unwrap_or(true);
        let text = render_chat(
            s,
            messages,
            None,
            add_generation_prompt,
            f.object("chat_template_kwargs")?,
        )?;
        s.tokenizer
            .encode(&text, f.bool("add_special_tokens")?.unwrap_or(false))
    } else {
        let prompt = f
            .str("prompt")?
            .ok_or_else(|| ApiError::bad("`prompt` or `messages` is required"))?;
        s.tokenizer
            .encode(prompt, f.bool("add_special_tokens")?.unwrap_or(true))
    };
    Ok(json_response(
        200,
        &json!({"count": tokens.len(), "max_model_len": s.options.max_model_len, "tokens": tokens}),
    ))
}

fn detokenize(s: &Server, body: &Value) -> ApiResult<Response> {
    let ids = token_list(body.get("tokens"))
        .ok_or_else(|| ApiError::bad("`tokens` must be a list of token ids"))?;
    if let Some(bad) = ids
        .iter()
        .find(|&&t| t as usize >= s.tokenizer.vocab_size())
    {
        return Err(ApiError::bad(format!("token id {bad} is out of range")));
    }
    Ok(json_response(
        200,
        &json!({"prompt": s.tokenizer.decode(&ids, false)}),
    ))
}

fn token_list(v: Option<&Value>) -> Option<Vec<u32>> {
    v?.as_array()?
        .iter()
        .map(|t| t.as_u64().and_then(|n| u32::try_from(n).ok()))
        .collect()
}

// ------------------------------------------------------------------------------- chat

/// `OpenAI` content as a list of parts becomes text (vLLM's "string" content format for text-only
/// models). With `vision`, a message with image parts keeps its list (the chat template renders
/// an image as its placeholder); otherwise anything but text parts is refused.
fn flatten_messages(messages: &Value, vision: bool) -> ApiResult<Value> {
    let list = messages
        .as_array()
        .ok_or_else(|| ApiError::bad("`messages` must be a list"))?;
    if list.is_empty() {
        return Err(ApiError::bad("`messages` is empty"));
    }
    let mut out = Vec::with_capacity(list.len());
    for m in list {
        if !m.is_object() || m.get("role").and_then(Value::as_str).is_none() {
            return Err(ApiError::bad("every message needs a `role`"));
        }
        let mut m = m.clone();
        let has_image = |parts: &[Value]| {
            parts.iter().any(|p| {
                matches!(
                    p.get("type").and_then(Value::as_str),
                    Some("image_url" | "image")
                )
            })
        };
        if let Some(Value::Array(parts)) = m.get("content")
            && vision
            && has_image(parts)
        {
            if let Some(p) = parts.iter().find(|p| {
                !matches!(
                    p.get("type").and_then(Value::as_str),
                    Some("text" | "image_url" | "image")
                )
            }) {
                return Err(ApiError::bad(format!(
                    "content part `{}` is not supported",
                    p.get("type").and_then(Value::as_str).unwrap_or("?")
                )));
            }
        } else if let Some(Value::Array(parts)) = m.get("content") {
            let mut texts = Vec::new();
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => texts.push(
                        p.get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    ),
                    other => {
                        return Err(ApiError::bad(format!(
                            "content part `{}` is not supported (text-only model)",
                            other.unwrap_or("?")
                        )));
                    }
                }
            }
            if let Some(obj) = m.as_object_mut() {
                obj.insert("content", Value::String(texts.join("\n")));
            }
        }
        out.push(m);
    }
    Ok(Value::Array(out))
}

/// Refuses work the engine cannot take: a stopped engine, or `n` more requests over the
/// `--max-pending-requests` cap (503, so clients and proxies retry later).
fn admit(s: &Server, n: usize) -> ApiResult<()> {
    if s.engine.stopped() {
        return Err(ApiError::unavailable("the engine has stopped (GPU error)"));
    }
    if !s.engine.has_room(n) {
        return Err(ApiError::unavailable(format!(
            "the server is busy ({} requests pending); retry later",
            s.engine.pending()
        )));
    }
    Ok(())
}

/// The URLs of a chat's image parts, in prompt order.
fn image_urls(messages: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for m in messages.as_array().map(Vec::as_slice).unwrap_or_default() {
        for p in m
            .get("content")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
        {
            let url = match p.get("type").and_then(Value::as_str) {
                Some("image_url") => p
                    .get("image_url")
                    .and_then(|u| u.get("url").or(Some(u)))
                    .and_then(Value::as_str),
                Some("image") => p.get("image").and_then(Value::as_str),
                _ => continue,
            };
            out.push(url.unwrap_or_default().to_string());
        }
    }
    out
}

/// Decodes a `data:` URL image (PNG, JPEG, GIF, WebP) and preprocesses it for the tower.
fn load_image(
    url: &str,
    vision: &bellows_model::vision::VisionConfig,
) -> ApiResult<bellows_model::vision::VisionInput> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ApiError::bad(
            "only data: URLs are supported for images (base64-encoded)",
        ));
    };
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| ApiError::bad("malformed data: URL"))?;
    if !meta.ends_with(";base64") {
        return Err(ApiError::bad("image data: URLs must be base64-encoded"));
    }
    let bytes =
        base64(data).ok_or_else(|| ApiError::bad("invalid base64 in the image data: URL"))?;
    let img = quench_image::decode(&bytes)
        .map_err(|e| ApiError::bad(format!("cannot read the image: {e:?}")))?;
    bellows_model::vision::preprocess(&img.rgba, img.width, img.height, vision)
        .map_err(|e| ApiError::bad(e.to_string()))
}

/// Standard base64 (padding optional, whitespace ignored).
fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// The template leaves one placeholder per image; each becomes as many as the image has
/// embeddings.
fn expand_image_pads(
    prompt: &[u32],
    images: &[bellows_model::vision::VisionInput],
    vision: &bellows_model::vision::VisionConfig,
) -> ApiResult<Vec<u32>> {
    let pads = prompt.iter().filter(|&&t| t == vision.image_token).count();
    if pads != images.len() {
        return Err(ApiError::bad(format!(
            "the prompt has {pads} image placeholders for {} images",
            images.len()
        )));
    }
    let mut out = Vec::with_capacity(
        prompt.len() + images.iter().map(|i| i.tokens(vision.merge)).sum::<usize>(),
    );
    let mut next = images.iter();
    for &t in prompt {
        if t == vision.image_token {
            let n = next.next().map_or(1, |i| i.tokens(vision.merge));
            out.extend(std::iter::repeat_n(t, n));
        } else {
            out.push(t);
        }
    }
    Ok(out)
}

fn render_chat(
    s: &Server,
    messages: &Value,
    tools: Option<&Value>,
    add_generation_prompt: bool,
    kwargs: Option<&Map>,
) -> ApiResult<String> {
    let template = s
        .template
        .as_ref()
        .ok_or_else(|| ApiError::bad("this model has no chat template; use /v1/completions"))?;
    let messages = flatten_messages(messages, s.options.vision.is_some())?;
    template
        .render(&messages, tools, add_generation_prompt, kwargs)
        .map_err(|e| ApiError::bad(e.to_string()))
}

/// `continue_final_message`: the render up to the end of the last message's content (what
/// follows it, such as `<|im_end|>`, is dropped), as HF's `apply_chat_template`.
fn cut_after_final_message(rendered: &str, messages: &Value) -> ApiResult<String> {
    let last = flatten_messages(messages, true)?
        .as_array()
        .and_then(|m| m.last().cloned())
        .unwrap_or(Value::Null);
    let content = last
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    for needle in [content.as_str(), content.trim()] {
        if let Some(at) = rendered.rfind(needle).filter(|_| !needle.is_empty()) {
            return Ok(rendered[..at + needle.len()].to_string());
        }
    }
    Err(ApiError::bad(
        "continue_final_message: the final message is not in the rendered prompt",
    ))
}

#[allow(clippy::too_many_lines)]
async fn chat(s: &Arc<Server>, body: &Value) -> ApiResult<Response> {
    if s.options.task != Task::Generate {
        return Err(ApiError::bad(not_generative(s.options.task)));
    }
    let f = Fields(body);
    let mut request = Generation::parse(s, body)?;
    let messages = f
        .get("messages")
        .ok_or_else(|| ApiError::bad("`messages` is required"))?;
    let tools = f
        .get("tools")
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let tool_choice = f.get("tool_choice");
    // A named or "required" tool choice is structured output over the tools' parameters.
    let forced = guided::tool_choice(tool_choice, tools)?;
    if let Some((_, grammar)) = &forced {
        request.guide = Some(grammar.clone());
    }
    let choice = tool_choice.and_then(Value::as_str).unwrap_or("auto");
    let parse_tools =
        tools.is_some() && choice == "auto" && forced.is_none() && s.options.tool_parser;
    let tool_defs: Option<Vec<Value>> =
        parse_tools.then(|| tools.and_then(Value::as_array).cloned().unwrap_or_default());
    if tools.is_some() && choice == "auto" && forced.is_none() && !s.options.tool_parser {
        return Err(ApiError::bad(
            "\"auto\" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set",
        ));
    }
    let continue_final = f.bool("continue_final_message")?.unwrap_or(false);
    let add_generation_prompt = f.bool("add_generation_prompt")?.unwrap_or(!continue_final);
    if continue_final && add_generation_prompt {
        return Err(ApiError::bad(
            "continue_final_message and add_generation_prompt can not both be true",
        ));
    }
    let mut prompt_text = render_chat(
        s,
        messages,
        tools,
        add_generation_prompt,
        f.object("chat_template_kwargs")?,
    )?;
    if continue_final {
        prompt_text = cut_after_final_message(&prompt_text, messages)?;
    }
    let mut prompt = s.tokenizer.encode(&prompt_text, false);
    if let Some(vision) = &s.options.vision {
        let urls = image_urls(messages);
        if let Some(max) = s.options.max_images
            && urls.len() > max
        {
            return Err(ApiError::bad(format!(
                "At most {max} image(s) may be provided in one prompt."
            )));
        }
        request.images = urls
            .iter()
            .map(|u| load_image(u, vision))
            .collect::<ApiResult<_>>()?;
        prompt = expand_image_pads(&prompt, &request.images, vision)?;
    }
    // A template that opens the block in the prompt (Qwen3.5 and later with thinking on) starts
    // the output inside it, whatever the parser: only `</think>` will appear.
    let reasoning = s.options.reasoning_parser.map(|inside| {
        inside || crate::budget::Start::of(&prompt_text) == crate::budget::Start::Inside
    });
    // With a reasoning parser, guided output starts once the reasoning block is closed (it may
    // already be closed in the prompt, as Qwen3 does with thinking off).
    if request.guide.is_some()
        && reasoning.is_some()
        && !prompt_text.trim_end().ends_with("</think>")
    {
        request.guide_after = s.tokenizer.added_token("</think>");
    }
    if s.options.reasoning_budget.is_some() {
        request.thinking = Some(crate::budget::Start::of(&prompt_text));
    }
    let mut job = Job::submit(s, &prompt, &request, &|_| {
        TextPipeline::new(
            request.stop.clone(),
            request.skip_special_tokens,
            reasoning,
            tool_defs.clone(),
        )
        .with_min_tokens(request.min_tokens)
    })?;
    let forced = forced.map(|f| f.0);
    job.forced = forced.clone();
    let id = s.id("chatcmpl");
    if request.stream {
        Ok(stream(
            s.clone(),
            job,
            id,
            Style::Chat,
            request.include_usage,
            request.logprobs.is_some(),
        ))
    } else {
        let done = job.collect(s).await?;
        let usage = done.usage;
        let choices: Vec<Value> = done
            .choices
            .into_iter()
            .enumerate()
            .map(|(i, mut c)| {
                if let Some(f) = &forced {
                    c.calls = guided::forced_calls(f, &c.text.content);
                    c.text.content.clear();
                }
                let mut message = Map::new();
                message.insert("role", Value::from("assistant"));
                let content = if c.text.content.is_empty() && !c.calls.is_empty() {
                    Value::Null
                } else {
                    Value::String(c.text.content)
                };
                message.insert("content", content);
                if reasoning.is_some() {
                    let r = if c.text.reasoning.is_empty() {
                        Value::Null
                    } else {
                        Value::String(c.text.reasoning)
                    };
                    message.insert("reasoning_content", r);
                }
                message.insert(
                    "tool_calls",
                    Value::Array(
                        c.calls
                            .iter()
                            .enumerate()
                            .map(|(k, t)| tool_call_json(t, &s.id("chatcmpl-tool"), k, false))
                            .collect(),
                    ),
                );
                let logprobs = if request.logprobs.is_some() {
                    chat_logprobs(s, &c.logprobs)
                } else {
                    Value::Null
                };
                json!({
                    "index": i,
                    "message": Value::Object(message),
                    "logprobs": logprobs,
                    "finish_reason": finish_name(c.finish, calls_finish(forced.as_ref(), &c.calls)),
                    "stop_reason": null,
                })
            })
            .collect();
        Ok(json_response(
            200,
            &json!({
                "id": id,
                "object": "chat.completion",
                "created": unix_time(),
                "model": s.options.served_model_name,
                "choices": choices,
                "usage": usage,
            }),
        ))
    }
}

/// A token's text for logprobs (special tokens included, as vLLM).
fn token_text(s: &Server, id: u32) -> String {
    s.tokenizer.decode(&[id], false)
}

/// JSON has no -inf: clamp as vLLM does.
fn finite(lp: f32) -> f64 {
    f64::from(lp).max(-9999.0)
}

/// Chat `logprobs`: `{"content": [{token, logprob, bytes, top_logprobs}]}`.
fn chat_logprobs(s: &Server, lps: &[Logprob]) -> Value {
    let entry = |id: u32, lp: f32| {
        let text = token_text(s, id);
        let bytes: Vec<Value> = text
            .as_bytes()
            .iter()
            .map(|&b| Value::from(u64::from(b)))
            .collect();
        (text, bytes, finite(lp))
    };
    let content: Vec<Value> = lps
        .iter()
        .map(|lp| {
            let (token, bytes, logprob) = entry(lp.token, lp.logprob);
            let top: Vec<Value> = lp
                .top
                .iter()
                .map(|&(t, l)| {
                    let (token, bytes, logprob) = entry(t, l);
                    json!({"token": token, "logprob": logprob, "bytes": bytes})
                })
                .collect();
            json!({"token": token, "logprob": logprob, "bytes": bytes, "top_logprobs": top})
        })
        .collect();
    json!({"content": content})
}

/// Completions `logprobs` (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`), with
/// offsets starting at `offset`; also returns the offset after the last token.
fn completion_logprobs(s: &Server, lps: &[Logprob], mut offset: usize) -> (Value, usize) {
    let (mut tokens, mut values, mut tops, mut offsets) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for lp in lps {
        let text = token_text(s, lp.token);
        offsets.push(Value::from(offset as u64));
        offset += text.chars().count();
        tokens.push(Value::String(text));
        values.push(Value::from(finite(lp.logprob)));
        let mut top = Map::new();
        for &(t, l) in &lp.top {
            top.insert(token_text(s, t), Value::from(finite(l)));
        }
        tops.push(Value::Object(top));
    }
    (
        json!({"tokens": tokens, "token_logprobs": values, "top_logprobs": tops, "text_offset": offsets}),
        offset,
    )
}

/// A tool call in the `OpenAI` shape; `id` comes from the server's counter, so ids are unique per
/// server run.
fn tool_call_json(call: &ToolCall, id: &str, index: usize, with_index: bool) -> Value {
    let mut v = json!({
        "id": id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    });
    if with_index && let Some(o) = v.as_object_mut() {
        o.insert("index", Value::from(index));
    }
    v
}

/// Whether calls make the finish reason `tool_calls`: parsed and `required` calls do, a named
/// tool choice does not (as vLLM).
fn calls_finish(forced: Option<&guided::Forced>, calls: &[ToolCall]) -> bool {
    !calls.is_empty() && !matches!(forced, Some(guided::Forced::Named(_)))
}

fn finish_name(reason: Option<FinishReason>, tool_calls: bool) -> &'static str {
    match reason {
        _ if tool_calls => "tool_calls",
        Some(FinishReason::Length) => "length",
        _ => "stop",
    }
}

// ------------------------------------------------------------------------------- completions

async fn completions(s: &Arc<Server>, body: &Value) -> ApiResult<Response> {
    if s.options.task != Task::Generate {
        return Err(ApiError::bad(not_generative(s.options.task)));
    }
    let f = Fields(body);
    let request = Generation::parse(s, body)?;
    let echo = f.bool("echo")?.unwrap_or(false);
    if echo && request.logprobs.is_some() {
        return Err(ApiError::bad(
            "echo with logprobs (prompt logprobs) is not supported",
        ));
    }
    let add_special = f.bool("add_special_tokens")?.unwrap_or(true);
    let prompt = match f.get("prompt") {
        Some(Value::String(text)) => s.tokenizer.encode(text, add_special),
        Some(Value::Array(list)) if list.len() == 1 && list[0].is_string() => s
            .tokenizer
            .encode(list[0].as_str().unwrap_or_default(), add_special),
        Some(v @ Value::Array(_)) => token_list(Some(v)).ok_or_else(|| {
            ApiError::bad("`prompt` must be a string, one string in a list, or token ids")
        })?,
        _ => return Err(ApiError::bad("`prompt` is required")),
    };
    let echoed = echo.then(|| s.tokenizer.decode(&prompt, request.skip_special_tokens));
    let mut job = Job::submit(s, &prompt, &request, &|_| {
        TextPipeline::new(
            request.stop.clone(),
            request.skip_special_tokens,
            None,
            None,
        )
        .with_min_tokens(request.min_tokens)
    })?;
    job.echo = echoed.clone();
    let id = s.id("cmpl");
    if request.stream {
        return Ok(stream(
            s.clone(),
            job,
            id,
            Style::Completion,
            request.include_usage,
            request.logprobs.is_some(),
        ));
    }
    let done = job.collect(s).await?;
    let choices: Vec<Value> = done
        .choices
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let logprobs = if request.logprobs.is_some() {
                completion_logprobs(s, &c.logprobs, 0).0
            } else {
                Value::Null
            };
            let text = match &echoed {
                Some(p) => format!("{p}{}", c.text.content),
                None => c.text.content,
            };
            json!({
                "index": i,
                "text": text,
                "logprobs": logprobs,
                "finish_reason": finish_name(c.finish, false),
                "stop_reason": null,
            })
        })
        .collect();
    Ok(json_response(
        200,
        &json!({
            "id": id,
            "object": "text_completion",
            "created": unix_time(),
            "model": s.options.served_model_name,
            "choices": choices,
            "usage": done.usage,
        }),
    ))
}

// ------------------------------------------------------------------------------- running

/// One finished choice.
struct Choice {
    text: Delta,
    calls: Vec<ToolCall>,
    finish: Option<FinishReason>,
    logprobs: Vec<Logprob>,
}

struct Finished {
    choices: Vec<Choice>,
    usage: Value,
}

/// `n` engine requests for one prompt, their events on one channel.
struct Job {
    events: mpsc::UnboundedReceiver<(usize, Event)>,
    aborted: Arc<Vec<AtomicBool>>,
    pipelines: Vec<TextPipeline>,
    prompt_tokens: usize,
    /// Completions `echo`: the prompt text, streamed first.
    echo: Option<String>,
    /// A forcing tool choice: the content becomes tool calls.
    forced: Option<guided::Forced>,
}

impl Job {
    fn submit(
        s: &Server,
        prompt: &[u32],
        request: &Generation,
        pipeline: &impl Fn(usize) -> TextPipeline,
    ) -> ApiResult<Self> {
        let max_len = s.options.max_model_len as usize;
        if prompt.is_empty() {
            return Err(ApiError::bad("the prompt is empty"));
        }
        if prompt.len() >= max_len {
            return Err(ApiError::bad(format!(
                "This model's maximum context length is {max_len} tokens. However, your request has {} input tokens.",
                prompt.len()
            )));
        }
        let room = max_len - prompt.len();
        let max_tokens = match request.max_tokens {
            Some(n) if n > room => {
                return Err(ApiError::bad(format!(
                    "This model's maximum context length is {max_len} tokens. However, you requested {} tokens ({} in the input, {n} for the completion). Please reduce the length of the input or the completion.",
                    prompt.len() + n,
                    prompt.len()
                )));
            }
            Some(n) => n,
            None => room,
        };
        let (tx, events) = mpsc::unbounded_channel();
        let aborted: Arc<Vec<AtomicBool>> =
            Arc::new((0..request.n).map(|_| AtomicBool::new(false)).collect());
        let eos: Arc<[u32]> = s.options.eos.clone().into();
        let vocab = request.guide.as_ref().map(|_| s.vocab());
        let prompt_tokens = prompt.len();
        admit(s, request.n)?;
        for i in 0..request.n {
            let mut params = request.params.clone();
            params.seed = params.seed.map(|seed| seed.wrapping_add(i as u64));
            let tx = tx.clone();
            let flags = aborted.clone();
            let job = EngineRequest {
                prompt: prompt.to_vec(),
                kind: RequestKind::Generate {
                    params,
                    max_tokens,
                    min_tokens: request.min_tokens,
                    stop_tokens: request.stop_token_ids.clone(),
                    ignore_eos: request.ignore_eos,
                    logprobs: request.logprobs,
                },
                constraint: {
                    let guided: Option<Box<dyn bellows_engine::Constraint>> =
                        match (&request.guide, &vocab) {
                            (Some(g), Some(v)) => Some(Box::new(guided::Guided::new(
                                g,
                                v.clone(),
                                eos.clone(),
                                request.guide_after,
                            ))),
                            _ => None,
                        };
                    match (&s.options.reasoning_budget, request.thinking) {
                        (Some(b), Some(start)) => Some(Box::new(crate::budget::Limited::new(
                            b.clone(),
                            start,
                            guided,
                        ))),
                        _ => guided,
                    }
                },
                sink: Box::new(move |e| {
                    !flags[i].load(Ordering::Relaxed) && tx.send((i, e)).is_ok()
                }),
                images: request.images.clone(),
            };
            if let Err(e) = s.engine.submit(job) {
                // Only fails once the engine thread is gone, so nothing submitted runs; mark
                // the earlier choices aborted all the same.
                for f in aborted.iter() {
                    f.store(true, Ordering::Relaxed);
                }
                return Err(ApiError::internal(e));
            }
        }
        Ok(Self {
            events,
            aborted,
            pipelines: (0..request.n).map(pipeline).collect(),
            prompt_tokens,
            echo: None,
            forced: None,
        })
    }

    /// Abort everything still running (the client went away).
    fn abort_all(&self) {
        for f in self.aborted.iter() {
            f.store(true, Ordering::Relaxed);
        }
    }

    /// Runs to the end, without streaming.
    async fn collect(mut self, s: &Server) -> ApiResult<Finished> {
        let n = self.pipelines.len();
        let mut choices: Vec<Choice> = (0..n)
            .map(|_| Choice {
                text: Delta::default(),
                calls: Vec::new(),
                finish: None,
                logprobs: Vec::new(),
            })
            .collect();
        let mut tokens = vec![0usize; n];
        let mut open = n;
        while open > 0 {
            let Some((i, event)) = self.events.recv().await else {
                return Err(ApiError::internal("the engine stopped"));
            };
            if choices[i].finish.is_some() {
                continue;
            }
            let reason = match event {
                Event::Logprob(lp) => {
                    choices[i].logprobs.push(lp);
                    continue;
                }
                Event::Token(t) => {
                    tokens[i] += 1;
                    let d = self.pipelines[i].push(&s.tokenizer, t);
                    choices[i].text.reasoning.push_str(&d.reasoning);
                    choices[i].text.content.push_str(&d.content);
                    if !self.pipelines[i].stopped() {
                        continue;
                    }
                    self.aborted[i].store(true, Ordering::Relaxed);
                    FinishReason::Stop
                }
                Event::Finished(r) => r,
                Event::Error(kind, e) => {
                    self.abort_all();
                    return Err(ApiError::engine(kind, e));
                }
                Event::Embedding(_) => continue,
            };
            let (d, calls) = self.pipelines[i].finish();
            choices[i].text.reasoning.push_str(&d.reasoning);
            choices[i].text.content.push_str(&d.content);
            choices[i].calls = calls;
            choices[i].finish = Some(reason);
            let r = &mut choices[i].text.reasoning;
            *r = r.trim_matches('\n').to_string();
            open -= 1;
        }
        for c in &choices {
            if let Some(r) = c.finish {
                count_success(s, r, 1);
            }
        }
        let completion: usize = tokens.iter().sum();
        Ok(Finished {
            choices,
            usage: usage(self.prompt_tokens, completion),
        })
    }
}

fn usage(prompt: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion})
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    Chat,
    Completion,
}

/// SSE response: a task turns engine events into chunks; dropping the response (client gone)
/// aborts the engine requests.
#[allow(clippy::too_many_lines)]
fn stream(
    s: Arc<Server>,
    mut job: Job,
    id: String,
    style: Style,
    include_usage: bool,
    logprobs: bool,
) -> Response {
    let (tx, rx) = mpsc::channel::<Sse>(64);
    let model = s.options.served_model_name.clone();
    let created = unix_time();
    let object = if style == Style::Chat {
        "chat.completion.chunk"
    } else {
        "text_completion"
    };
    let chunk = move |choice: Value, usage: Option<Value>| {
        let mut v = json!({"id": id, "object": object, "created": created, "model": model, "choices": [choice]});
        if let Some(u) = usage
            && let Some(o) = v.as_object_mut()
        {
            o.insert("choices", Value::Array(Vec::new()));
            o.insert("usage", u);
        }
        Sse::new().data(quench_serde::json::to_string(&v))
    };
    let reasoning = s.options.reasoning_parser.is_some();
    let piece = move |i: usize, d: &Delta, finish: Option<&str>| -> Option<Value> {
        if d.is_empty() && finish.is_none() {
            return None;
        }
        Some(match style {
            Style::Chat => {
                let mut delta = Map::new();
                if !d.content.is_empty() {
                    delta.insert("content", Value::String(d.content.clone()));
                }
                if reasoning && !d.reasoning.is_empty() {
                    delta.insert("reasoning_content", Value::String(d.reasoning.clone()));
                }
                json!({"index": i, "delta": Value::Object(delta), "logprobs": null, "finish_reason": finish})
            }
            Style::Completion => {
                json!({"index": i, "text": d.content, "logprobs": null, "finish_reason": finish})
            }
        })
    };
    // Logprobs of the tokens since the last chunk go out with the next chunk of that choice.
    let attach =
        move |s: &Server, mut v: Value, pending: &mut Vec<Logprob>, offset: &mut usize| -> Value {
            if !logprobs || pending.is_empty() {
                return v;
            }
            let lps = std::mem::take(pending);
            let value = match style {
                Style::Chat => chat_logprobs(s, &lps),
                Style::Completion => {
                    let (value, next) = completion_logprobs(s, &lps, *offset);
                    *offset = next;
                    value
                }
            };
            if let Some(o) = v.as_object_mut() {
                o.insert("logprobs", value);
            }
            v
        };
    tokio::spawn(async move {
        let n = job.pipelines.len();
        let mut pending: Vec<Vec<Logprob>> = vec![Vec::new(); n];
        // Forced tool calls: the content is held back and sent as calls at the end.
        let forced = job.forced.clone();
        let mut held = vec![String::new(); n];
        let mut offsets = vec![0usize; n];
        let mut tokens = vec![0usize; n];
        let mut finished = vec![false; n];
        let mut open = n;
        let send = |ev: Sse| {
            let tx = tx.clone();
            async move { tx.send(ev).await.is_ok() }
        };
        if let Some(text) = job.echo.take() {
            for i in 0..n {
                let first =
                    json!({"index": i, "text": text, "logprobs": null, "finish_reason": null});
                if !send(chunk(first, None)).await {
                    job.abort_all();
                    return;
                }
            }
        }
        if style == Style::Chat {
            for i in 0..n {
                let first = json!({"index": i, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null});
                if !send(chunk(first, None)).await {
                    job.abort_all();
                    return;
                }
            }
        }
        while open > 0 {
            let Some((i, event)) = job.events.recv().await else {
                break;
            };
            if finished[i] {
                continue;
            }
            let (delta, reason) = match event {
                Event::Logprob(lp) => {
                    pending[i].push(lp);
                    continue;
                }
                Event::Token(t) => {
                    tokens[i] += 1;
                    let d = job.pipelines[i].push(&s.tokenizer, t);
                    if job.pipelines[i].stopped() {
                        job.aborted[i].store(true, Ordering::Relaxed);
                        (d, Some(FinishReason::Stop))
                    } else {
                        (d, None)
                    }
                }
                Event::Finished(r) => (Delta::default(), Some(r)),
                Event::Error(kind, e) => {
                    let api = ApiError::engine(kind, e);
                    let err = json!({"error": {"message": api.message, "type": api.kind(), "code": api.status}});
                    let _ = send(Sse::new().data(quench_serde::json::to_string(&err))).await;
                    job.abort_all();
                    break;
                }
                Event::Embedding(_) => continue,
            };
            let mut delta = delta;
            if forced.is_some() {
                held[i].push_str(&std::mem::take(&mut delta.content));
            }
            if let Some(p) = piece(i, &delta, None)
                && !send(chunk(attach(&s, p, &mut pending[i], &mut offsets[i]), None)).await
            {
                job.abort_all();
                return;
            }
            let Some(reason) = reason else { continue };
            finished[i] = true;
            open -= 1;
            count_success(&s, reason, 1);
            let (mut rest, mut calls) = job.pipelines[i].finish();
            if let Some(f) = &forced {
                held[i].push_str(&std::mem::take(&mut rest.content));
                calls = guided::forced_calls(f, &held[i]);
            }
            if let Some(p) = piece(i, &rest, None) {
                let _ = send(chunk(attach(&s, p, &mut pending[i], &mut offsets[i]), None)).await;
            }
            if !calls.is_empty() {
                let list: Vec<Value> = calls
                    .iter()
                    .enumerate()
                    .map(|(k, c)| tool_call_json(c, &s.id("chatcmpl-tool"), k, true))
                    .collect();
                let p = json!({"index": i, "delta": {"tool_calls": list}, "logprobs": null, "finish_reason": null});
                let _ = send(chunk(p, None)).await;
            }
            let end = piece(
                i,
                &Delta::default(),
                Some(finish_name(
                    Some(reason),
                    calls_finish(forced.as_ref(), &calls),
                )),
            );
            if let Some(p) = end
                && !send(chunk(attach(&s, p, &mut pending[i], &mut offsets[i]), None)).await
            {
                job.abort_all();
                return;
            }
        }
        if include_usage {
            let u = usage(job.prompt_tokens, tokens.iter().sum());
            let _ = send(chunk(Value::Null, Some(u))).await;
        }
        let _ = send(Sse::new().data("[DONE]")).await;
    });
    Response::sse(quench_http::stream::receiver_stream(rx)).header("cache-control", "no-store")
}

fn not_generative(task: Task) -> &'static str {
    match task {
        Task::Classify => "this model is a cross-encoder: use /rerank or /score",
        _ => "this model serves embeddings only (/v1/embeddings)",
    }
}

// ------------------------------------------------------------------------------- rerank / score

/// The texts of `documents` (strings, or `{"text": ...}` objects as Cohere/Jina send).
fn texts(v: Option<&Value>, field: &str) -> ApiResult<Vec<String>> {
    let one = |d: &Value| -> ApiResult<String> {
        match d {
            Value::String(t) => Ok(t.clone()),
            Value::Object(o) => o
                .get("text")
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| {
                    ApiError::bad(format!(
                        "`{field}` entries must be strings or {{\"text\": ...}}"
                    ))
                }),
            _ => Err(ApiError::bad(format!("`{field}` entries must be strings"))),
        }
    };
    match v {
        Some(Value::Array(list)) => list.iter().map(one).collect(),
        Some(d @ (Value::String(_) | Value::Object(_))) => Ok(vec![one(d)?]),
        _ => Err(ApiError::bad(format!("`{field}` is required"))),
    }
}

/// Relevance of each (query, document) pair: the sigmoid of the classifier's single logit, as
/// vLLM's score/rerank for one-label cross-encoders. Pairs longer than `max_model_len` are
/// refused unless `truncate_prompt_tokens` cuts them (the end of the document goes; the closing
/// token stays).
async fn pair_scores(
    s: &Arc<Server>,
    f: &Fields<'_>,
    pairs: &[(&str, &str)],
) -> ApiResult<(Vec<f32>, usize)> {
    if s.options.task != Task::Classify {
        return Err(ApiError::bad(
            "this model is not a cross-encoder (start it with --runner pooling --convert classify)",
        ));
    }
    if let Some(model) = f.str("model")?
        && model != s.options.served_model_name
        && model != s.options.root
    {
        return Err(ApiError {
            status: 404,
            message: format!("The model `{model}` does not exist."),
        });
    }
    if pairs.is_empty() {
        return Err(ApiError::bad("nothing to score"));
    }
    let max_len = s.options.max_model_len as usize;
    let truncate = f
        .u64("truncate_prompt_tokens")?
        .map(|t| (t as usize).min(max_len));
    let mut prompts = Vec::with_capacity(pairs.len());
    for (q, d) in pairs {
        let mut ids = s.tokenizer.encode_pair(q, d);
        if let Some(t) = truncate
            && ids.len() > t
        {
            // Keep the start (the query) and the closing tokens.
            let tail = ids.split_off(t.saturating_sub(1));
            ids.push(*tail.last().unwrap_or(&0));
        }
        if ids.len() > max_len {
            return Err(ApiError::bad(format!(
                "This model's maximum context length is {max_len} tokens; a query/document pair has {} \
                 (use truncate_prompt_tokens)",
                ids.len()
            )));
        }
        prompts.push(ids);
    }
    let tokens: usize = prompts.iter().map(Vec::len).sum();
    admit(s, prompts.len())?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    for (i, prompt) in prompts.into_iter().enumerate() {
        let tx = tx.clone();
        s.engine
            .submit(embed_request(
                prompt,
                Box::new(move |e| tx.send((i, e)).is_ok()),
            ))
            .map_err(ApiError::internal)?;
    }
    drop(tx);
    let mut scores = vec![f32::NAN; pairs.len()];
    while let Some((i, event)) = rx.recv().await {
        match event {
            Event::Embedding(v) => {
                let [logit] = v[..] else {
                    return Err(ApiError::bad(format!(
                        "scoring needs a one-label classifier; this one has {}",
                        v.len()
                    )));
                };
                scores[i] = 1.0 / (1.0 + (-logit).exp());
            }
            Event::Error(kind, e) => return Err(ApiError::engine(kind, e)),
            _ => {}
        }
    }
    count_success(s, FinishReason::Done, pairs.len());
    Ok((scores, tokens))
}

/// `POST /rerank` (vLLM, Jina and Cohere shape): `{query, documents, top_n?, return_documents?}`
/// -> results by descending relevance.
async fn rerank(s: &Arc<Server>, body: &Value) -> ApiResult<Response> {
    let f = Fields(body);
    let query = f
        .str("query")?
        .ok_or_else(|| ApiError::bad("`query` is required"))?
        .to_string();
    let docs = texts(f.get("documents"), "documents")?;
    let pairs: Vec<(&str, &str)> = docs.iter().map(|d| (query.as_str(), d.as_str())).collect();
    let (scores, tokens) = pair_scores(s, &f, &pairs).await?;
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let top = match f.u64("top_n")? {
        Some(n) if n > 0 => (n as usize).min(docs.len()),
        _ => docs.len(),
    };
    let with_docs = f.bool("return_documents")?.unwrap_or(true);
    let results: Vec<Value> = order[..top]
        .iter()
        .map(|&i| {
            let mut r = json!({"index": i, "relevance_score": f64::from(scores[i])});
            if with_docs && let Value::Object(o) = &mut r {
                o.insert("document", json!({"text": docs[i]}));
            }
            r
        })
        .collect();
    Ok(json_response(
        200,
        &json!({
            "id": s.id("rerank"),
            "model": s.options.served_model_name,
            "usage": {"total_tokens": tokens},
            "results": results,
        }),
    ))
}

/// `POST /score` (vLLM): `text_1` against each `text_2` (one to many, or pairwise lists).
async fn score(s: &Arc<Server>, body: &Value) -> ApiResult<Response> {
    let f = Fields(body);
    let a = texts(f.get("text_1"), "text_1")?;
    let b = texts(f.get("text_2"), "text_2")?;
    let pairs: Vec<(&str, &str)> = match (a.len(), b.len()) {
        (1, _) => b.iter().map(|d| (a[0].as_str(), d.as_str())).collect(),
        (n, m) if n == m => a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x.as_str(), y.as_str()))
            .collect(),
        (n, m) => {
            return Err(ApiError::bad(format!(
                "text_1 has {n} entries and text_2 {m}: give one text_1 or as many as text_2"
            )));
        }
    };
    let (scores, tokens) = pair_scores(s, &f, &pairs).await?;
    let data: Vec<Value> = scores
        .iter()
        .enumerate()
        .map(|(i, &v)| json!({"index": i, "object": "score", "score": f64::from(v)}))
        .collect();
    Ok(json_response(
        200,
        &json!({
            "id": s.id("score"),
            "object": "list",
            "created": unix_time(),
            "model": s.options.served_model_name,
            "data": data,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens, "completion_tokens": 0},
        }),
    ))
}

// ------------------------------------------------------------------------------- embeddings

/// A pooled (embedding or score) request for the engine.
fn embed_request(prompt: Vec<u32>, sink: bellows_engine::Sink) -> EngineRequest {
    EngineRequest {
        prompt,
        kind: RequestKind::Embed,
        constraint: None,
        images: Vec::new(),
        sink,
    }
}

#[allow(clippy::too_many_lines)]
async fn embeddings(s: &Arc<Server>, body: &Value) -> ApiResult<Response> {
    if s.options.task != Task::Embed {
        return Err(ApiError::bad(match s.options.task {
            Task::Classify => "this model is a cross-encoder: use /rerank or /score",
            _ => "this model does not serve embeddings (start it with --task embed)",
        }));
    }
    let f = Fields(body);
    if let Some(model) = f.str("model")?
        && model != s.options.served_model_name
        && model != s.options.root
    {
        return Err(ApiError {
            status: 404,
            message: format!("The model `{model}` does not exist."),
        });
    }
    let inputs: Vec<Vec<u32>> = match f.get("input") {
        Some(Value::String(t)) => vec![s.tokenizer.encode(t, true)],
        Some(Value::Array(list)) if list.iter().all(Value::is_string) && !list.is_empty() => list
            .iter()
            .map(|t| s.tokenizer.encode(t.as_str().unwrap_or_default(), true))
            .collect(),
        Some(Value::Array(list)) if list.iter().all(Value::is_number) && !list.is_empty() => {
            vec![
                token_list(f.get("input"))
                    .ok_or_else(|| ApiError::bad("bad token ids in `input`"))?,
            ]
        }
        Some(Value::Array(list)) if list.iter().all(Value::is_array) && !list.is_empty() => list
            .iter()
            .map(|l| token_list(Some(l)).ok_or_else(|| ApiError::bad("bad token ids in `input`")))
            .collect::<ApiResult<_>>()?,
        _ => {
            return Err(ApiError::bad(
                "`input` must be a string, a list of strings, or token ids",
            ));
        }
    };
    let base64 = match f.str("encoding_format")? {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => return Err(ApiError::bad(format!("unknown encoding_format `{other}`"))),
    };
    let dimensions = f.u64("dimensions")?.map(|d| d as usize);
    let max_len = s.options.max_model_len as usize;
    for ids in &inputs {
        if ids.is_empty() || ids.len() > max_len {
            return Err(ApiError::bad(format!(
                "every input must have 1 to {max_len} tokens (got {})",
                ids.len()
            )));
        }
    }
    let prompt_tokens: usize = inputs.iter().map(Vec::len).sum();
    admit(s, inputs.len())?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let count = inputs.len();
    for (i, prompt) in inputs.into_iter().enumerate() {
        let tx = tx.clone();
        s.engine
            .submit(embed_request(
                prompt,
                Box::new(move |e| tx.send((i, e)).is_ok()),
            ))
            .map_err(ApiError::internal)?;
    }
    drop(tx);
    let mut vectors: Vec<Option<Vec<f32>>> = vec![None; count];
    while let Some((i, event)) = rx.recv().await {
        match event {
            Event::Embedding(mut v) => {
                if let Some(d) = dimensions {
                    if d == 0 || d > v.len() {
                        return Err(ApiError::bad(format!(
                            "dimensions must be 1 to {}",
                            v.len()
                        )));
                    }
                    v.truncate(d);
                }
                bellows_core::ops::l2_normalize(&mut v);
                vectors[i] = Some(v);
            }
            Event::Error(kind, e) => return Err(ApiError::engine(kind, e)),
            _ => {}
        }
    }
    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            let v = v.unwrap_or_default();
            let embedding = if base64 {
                Value::String(base64_f32(&v))
            } else {
                Value::Array(v.iter().map(|&x| Value::from(f64::from(x))).collect())
            };
            json!({"object": "embedding", "index": i, "embedding": embedding})
        })
        .collect();
    count_success(s, FinishReason::Done, count);
    Ok(json_response(
        200,
        &json!({
            "id": s.id("embd"),
            "object": "list",
            "created": unix_time(),
            "model": s.options.served_model_name,
            "data": data,
            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens, "completion_tokens": 0},
        }),
    ))
}

/// Little-endian f32 bytes in standard base64 (what the `OpenAI` SDK asks for by default).
fn base64_f32(v: &[f32]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]);
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_known_values() {
        assert_eq!(super::base64_f32(&[1.0]), "AACAPw==");
        assert_eq!(super::base64_f32(&[1.0, -2.0]), "AACAPwAAAMA=");
        assert_eq!(super::base64_f32(&[]), "");
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;
    use bellows_model::vision::VisionInput;

    #[test]
    fn base64_decodes_standard_and_url_alphabets() {
        assert_eq!(base64("aGVsbG8gd29ybGQ=").unwrap(), b"hello world");
        assert_eq!(base64("aGVsbG8\n gd29ybGQ").unwrap(), b"hello world");
        assert_eq!(base64("-_8=").unwrap(), base64("+/8=").unwrap());
        assert!(base64("a$b").is_none());
    }

    #[test]
    fn image_placeholders_expand_to_each_images_tokens() {
        let mut vision = bellows_model::vision::VisionConfig {
            depth: 1,
            hidden: 8,
            heads: 1,
            intermediate: 8,
            out_hidden: 8,
            patch: 16,
            temporal: 2,
            merge: 2,
            channels: 3,
            positions: 4,
            image_token: 9,
            vision_start: 7,
            vision_end: 8,
            mean: [0.5; 3],
            std: [0.5; 3],
            min_pixels: 0,
            max_pixels: u64::MAX,
        };
        let img = |h: u32, w: u32| VisionInput {
            patches: Vec::new(),
            grid: [1, h, w],
        };
        let prompt = [1, 7, 9, 8, 2, 7, 9, 8];
        let out = expand_image_pads(&prompt, &[img(2, 4), img(4, 4)], &vision).unwrap();
        assert_eq!(out, [1, 7, 9, 9, 8, 2, 7, 9, 9, 9, 9, 8]);
        assert!(expand_image_pads(&prompt, &[img(2, 2)], &vision).is_err());
        vision.image_token = 5;
        assert!(expand_image_pads(&prompt, &[img(2, 2)], &vision).is_err());
    }

    #[test]
    fn image_urls_in_prompt_order() {
        let m = json!([
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:a"}}, {"type": "text", "text": "x"}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "image", "image": "data:b"}, {"type": "image_url", "image_url": {"url": "data:c"}}]},
        ]);
        assert_eq!(image_urls(&m), ["data:a", "data:b", "data:c"]);
        assert!(
            load_image(
                "https://example.com/x.png",
                &bellows_model::vision::VisionConfig {
                    depth: 1,
                    hidden: 8,
                    heads: 1,
                    intermediate: 8,
                    out_hidden: 8,
                    patch: 16,
                    temporal: 2,
                    merge: 2,
                    channels: 3,
                    positions: 4,
                    image_token: 9,
                    vision_start: 7,
                    vision_end: 8,
                    mean: [0.5; 3],
                    std: [0.5; 3],
                    min_pixels: 0,
                    max_pixels: u64::MAX,
                }
            )
            .is_err()
        );
    }
}
