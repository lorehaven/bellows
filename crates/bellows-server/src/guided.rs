//! Structured output: request fields to a [`Grammar`], and the engine [`Constraint`] that
//! follows it token by token.

use std::sync::Arc;

use bellows_engine::Constraint;
use bellows_guide::{Grammar, Matcher};
use bellows_tokenizer::Tokenizer;
use quench_serde::{Value, json};

use crate::api::{ApiError, ApiResult, Fields};

/// Every token's bytes (empty for special tokens, which guided output never contains).
#[derive(Debug)]
pub struct Vocab {
    bytes: Vec<Vec<u8>>,
}

impl Vocab {
    pub fn new(tokenizer: &Tokenizer) -> Self {
        // `vocab_size` covers added tokens too; logit rows past it (padded embeddings) are
        // empty, as `get` returns for them.
        let mut bytes: Vec<Vec<u8>> = (0..tokenizer.vocab_size() as u32)
            .map(|id| tokenizer.decode_bytes(&[id], true))
            .collect();
        while bytes.last().is_some_and(Vec::is_empty) {
            bytes.pop();
        }
        Self { bytes }
    }

    fn get(&self, token: u32) -> &[u8] {
        self.bytes.get(token as usize).map_or(&[], Vec::as_slice)
    }
}

/// One choice's constraint.
#[derive(Debug)]
pub struct Guided {
    matcher: Matcher,
    vocab: Arc<Vocab>,
    eos: Arc<[u32]>,
    /// Unconstrained until this token (the end of the reasoning block).
    wait_for: Option<u32>,
}

impl Guided {
    pub fn new(
        grammar: &Arc<Grammar>,
        vocab: Arc<Vocab>,
        eos: Arc<[u32]>,
        wait_for: Option<u32>,
    ) -> Self {
        Self {
            matcher: grammar.start(),
            vocab,
            eos,
            wait_for,
        }
    }
}

impl Constraint for Guided {
    fn allows(&self, token: u32) -> bool {
        if self.wait_for.is_some() {
            return true;
        }
        if self.eos.contains(&token) {
            return self.matcher.can_end();
        }
        let bytes = self.vocab.get(token);
        !bytes.is_empty() && self.matcher.accepts(bytes)
    }

    fn advance(&mut self, token: u32) {
        if let Some(w) = self.wait_for {
            if token == w {
                self.wait_for = None;
            }
            return;
        }
        if !self.eos.contains(&token) {
            let bytes = self.vocab.get(token).to_vec();
            self.matcher.advance(&bytes);
        }
    }

    fn only(&self) -> Option<&[u32]> {
        (self.wait_for.is_none() && self.matcher.is_closed()).then_some(&self.eos[..])
    }
}

fn schema_grammar(schema: &Value) -> ApiResult<Arc<Grammar>> {
    let schema = match schema {
        // guided_json may be the schema's JSON text.
        Value::String(text) => quench_serde::json::parse(text)
            .map_err(|e| ApiError::bad(format!("bad JSON schema: {e}")))?,
        other => other.clone(),
    };
    Grammar::json_schema(&schema)
        .map_err(|e| ApiError::bad(format!("unsupported JSON schema: {e}")))
}

fn choice_grammar(v: &Value) -> ApiResult<Arc<Grammar>> {
    let list: Vec<String> = v
        .as_array()
        .and_then(|l| l.iter().map(|c| c.as_str().map(String::from)).collect())
        .ok_or_else(|| ApiError::bad("a guided choice must be a list of strings"))?;
    Grammar::choice(&list).map_err(|e| ApiError::bad(e.to_string()))
}

/// The grammar the request asks for: `response_format`, vLLM's `guided_json` /
/// `guided_choice`, or `structured_outputs` (`json`, `choice`).
pub fn requested(body: &Value) -> ApiResult<Option<Arc<Grammar>>> {
    let f = Fields(body);
    if let Some(rf) = f.object("response_format")? {
        match rf.get("type").and_then(Value::as_str) {
            Some("text") | None => {}
            Some("json_object") => return Ok(Some(Grammar::any_object())),
            Some("json_schema") => {
                let schema = rf
                    .get("json_schema")
                    .and_then(|j| j.get("schema"))
                    .ok_or_else(|| {
                        ApiError::bad("response_format json_schema needs `json_schema.schema`")
                    })?;
                return schema_grammar(schema).map(Some);
            }
            Some(other) => {
                return Err(ApiError::bad(format!(
                    "response_format type `{other}` is not supported"
                )));
            }
        }
    }
    let so = f.object("structured_outputs")?;
    let pick = |vllm: &str, so_key: &str| {
        f.get(vllm)
            .or_else(|| so.and_then(|o| o.get(so_key)).filter(|v| !v.is_null()))
    };
    if let Some(schema) = pick("guided_json", "json") {
        return schema_grammar(schema).map(Some);
    }
    if let Some(list) = pick("guided_choice", "choice") {
        return choice_grammar(list).map(Some);
    }
    for (vllm, so_key) in [("guided_regex", "regex"), ("guided_grammar", "grammar")] {
        if pick(vllm, so_key).is_some() {
            return Err(ApiError::bad(format!(
                "`{vllm}` / structured_outputs.{so_key} is not supported (JSON schemas and choices are)"
            )));
        }
    }
    Ok(None)
}

/// A tool choice that forces calls.
#[derive(Debug, Clone, PartialEq)]
pub enum Forced {
    /// `{"type": "function", "function": {"name": ...}}`: the output is that tool's arguments.
    Named(String),
    /// `"required"`: the output is a list of `{"name", "parameters"}`.
    Required,
}

/// The grammar of a forcing `tool_choice`, or None for `auto`/`none`.
pub fn tool_choice(
    choice: Option<&Value>,
    tools: Option<&Value>,
) -> ApiResult<Option<(Forced, Arc<Grammar>)>> {
    let tools: &[Value] = tools.and_then(Value::as_array).map_or(&[], Vec::as_slice);
    let function = |t: &Value| t.get("function").cloned().unwrap_or(Value::Null);
    let params = |f: &Value| {
        f.get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object"}))
    };
    match choice {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s == "auto" || s == "none" => Ok(None),
        Some(Value::String(s)) if s == "required" => {
            if tools.is_empty() {
                return Err(ApiError::bad("tool_choice \"required\" needs `tools`"));
            }
            let alts: Vec<Value> = tools
                .iter()
                .map(|t| {
                    let f = function(t);
                    json!({
                        "type": "object",
                        "properties": {"name": {"const": f.get("name").cloned().unwrap_or(Value::Null)}, "parameters": params(&f)},
                        "required": ["name", "parameters"]
                    })
                })
                .collect();
            let schema = json!({"type": "array", "minItems": 1, "items": {"anyOf": alts}});
            Ok(Some((Forced::Required, schema_grammar(&schema)?)))
        }
        Some(Value::String(s)) => Err(ApiError::bad(format!("unknown tool_choice `{s}`"))),
        Some(named) => {
            let name = named
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::bad("a named tool_choice needs `function.name`"))?;
            let tool = tools
                .iter()
                .find(|t| function(t).get("name").and_then(Value::as_str) == Some(name))
                .ok_or_else(|| {
                    ApiError::bad(format!(
                        "tool_choice names `{name}`, which is not in `tools`"
                    ))
                })?;
            Ok(Some((
                Forced::Named(name.to_string()),
                schema_grammar(&params(&function(tool)))?,
            )))
        }
    }
}

/// The calls in a forced tool-choice output.
pub fn forced_calls(forced: &Forced, text: &str) -> Vec<bellows_chat::tools::ToolCall> {
    use bellows_chat::tools::ToolCall;
    match forced {
        Forced::Named(name) => vec![ToolCall {
            name: name.clone(),
            arguments: text.trim().to_string(),
        }],
        Forced::Required => match quench_serde::json::parse(text.trim()) {
            Ok(Value::Array(list)) => list
                .iter()
                .filter_map(|c| {
                    let name = c.get("name")?.as_str()?.to_string();
                    let arguments =
                        quench_serde::json::to_string(c.get("parameters").unwrap_or(&Value::Null));
                    Some(ToolCall { name, arguments })
                })
                .collect(),
            _ => Vec::new(),
        },
    }
}
