//! Tool calls inside `<tool_call>` blocks, in either form the Qwen models write:
//!
//! * hermes (Qwen2.5/3 and many others): `<tool_call>\n{"name": "f", "arguments": {...}}\n</tool_call>`
//! * Qwen3-Coder XML: `<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>`;
//!   parameter values are typed by the tool's JSON schema (strings stay text, other types are
//!   read as JSON), as vLLM's `qwen3_coder` parser does.

use quench_serde::Value;

/// One parsed call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// The arguments as JSON text (`OpenAI` sends them as a string).
    pub arguments: String,
}

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";

/// Splits a finished completion into its text content and tool calls, without tool schemas
/// (see [`parse_tool_calls`]).
pub fn parse_hermes(text: &str) -> (String, Vec<ToolCall>) {
    parse_tool_calls(text, &[])
}

/// Splits a finished completion into its text content and tool calls. `tools` are the
/// request's `OpenAI` tool definitions; they type the parameters of XML-form calls. A block that
/// does not parse stays in the content (as vLLM's parsers do). Whitespace around a call
/// collapses: the run after a call is dropped, and a run at the very start or end of the
/// output is dropped once there is a call (see [`ToolStream`], which this runs).
pub fn parse_tool_calls(text: &str, tools: &[Value]) -> (String, Vec<ToolCall>) {
    let mut stream = ToolStream::new(tools.to_vec());
    let mut content = stream.push(text);
    let (rest, calls) = stream.finish();
    content.push_str(&rest);
    (content, calls)
}

fn parse_block(body: &str, tools: &[Value]) -> Option<ToolCall> {
    parse_call(body).or_else(|| parse_xml_call(body, tools))
}

fn parse_call(body: &str) -> Option<ToolCall> {
    let v = quench_serde::json::parse(body.trim()).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments").or_else(|| v.get("parameters")) {
        Some(Value::String(s)) => s.clone(),
        Some(a) => crate::json::python_dumps(a, None),
        None => "{}".to_string(),
    };
    Some(ToolCall { name, arguments })
}

/// The Qwen3-Coder form: `<function=name>` with `<parameter=key>value</parameter>` children.
fn parse_xml_call(body: &str, tools: &[Value]) -> Option<ToolCall> {
    let body = body.trim().strip_prefix("<function=")?;
    let (name, mut rest) = body.split_once('>')?;
    let name = name.trim();
    let rest_end = rest.rfind("</function>")?;
    if !rest[rest_end + "</function>".len()..].trim().is_empty() {
        return None;
    }
    rest = &rest[..rest_end];
    let schema = tools
        .iter()
        .map(|t| t.get("function").unwrap_or(t))
        .find(|f| f.get("name").and_then(Value::as_str) == Some(name))
        .and_then(|f| f.get("parameters"))
        .and_then(|p| p.get("properties"));
    let mut args = quench_serde::Map::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let after = rest.strip_prefix("<parameter=")?;
        let (key, after) = after.split_once('>')?;
        let end = after.find("</parameter>")?;
        let raw = &after[..end];
        // The model writes the value on its own lines: drop one leading and trailing newline.
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let kind = schema
            .and_then(|s| s.get(key.trim()))
            .and_then(|p| p.get("type"))
            .and_then(Value::as_str);
        args.insert(key.trim().to_string(), xml_value(raw, kind));
        rest = &after[end + "</parameter>".len()..];
    }
    Some(ToolCall {
        name: name.to_string(),
        arguments: crate::json::python_dumps(&Value::Object(args), None),
    })
}

/// A parameter value by its schema type: strings (and unknown parameters) as text, anything
/// else as JSON when it parses, else as text.
fn xml_value(raw: &str, kind: Option<&str>) -> Value {
    if matches!(kind, None | Some("string")) {
        return Value::String(raw.to_string());
    }
    quench_serde::json::parse(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
}

/// Streaming: holds text once a `<tool_call>` may be starting, so tool-call markup is never
/// sent as content. Each block is parsed when its `</tool_call>` arrives; text after it streams
/// on. Whitespace is held until something else follows, so the whitespace around a call
/// collapses to the run before it, and is dropped at the start (before a first call) and at
/// the end of an output that has calls. Without calls the content is the text unchanged.
#[derive(Debug, Default, Clone)]
pub struct ToolStream {
    buffer: String,
    in_call: bool,
    tools: Vec<Value>,
    calls: Vec<ToolCall>,
    /// Whitespace not yet sent.
    held_ws: String,
    /// Some non-whitespace content was sent.
    sent: bool,
    /// Right after a call: whitespace is dropped.
    after_call: bool,
}

impl ToolStream {
    /// A stream that types XML-form parameters by `tools` (the request's tool definitions).
    pub fn new(tools: Vec<Value>) -> Self {
        Self {
            tools,
            ..Self::default()
        }
    }

    /// Plain text: whitespace held, the rest sent after the held whitespace.
    fn text(&mut self, text: &str, out: &mut String) {
        for c in text.chars() {
            if c.is_whitespace() {
                if !self.after_call {
                    self.held_ws.push(c);
                }
            } else {
                self.after_call = false;
                self.sent = true;
                out.push_str(&self.held_ws);
                self.held_ws.clear();
                out.push(c);
            }
        }
    }

    /// A complete block (between the markers): a call, or content again if it does not parse.
    fn block(&mut self, body: &str, out: &mut String) {
        if let Some(call) = parse_block(body, &self.tools) {
            self.calls.push(call);
            if !self.sent {
                self.held_ws.clear();
            }
            self.after_call = true;
        } else {
            let whole = format!("{OPEN}{body}{CLOSE}");
            self.text(&whole, out);
        }
    }

    pub fn push(&mut self, text: &str) -> String {
        self.buffer.push_str(text);
        let mut out = String::new();
        loop {
            if self.in_call {
                let Some(end) = self.buffer[OPEN.len()..].find(CLOSE) else {
                    return out;
                };
                let body = self.buffer[OPEN.len()..OPEN.len() + end].to_string();
                self.buffer.drain(..OPEN.len() + end + CLOSE.len());
                self.in_call = false;
                self.block(&body, &mut out);
                continue;
            }
            if let Some(at) = self.buffer.find(OPEN) {
                let before: String = self.buffer.drain(..at).collect();
                self.text(&before, &mut out);
                self.in_call = true;
                continue;
            }
            let keep = (1..OPEN.len())
                .rev()
                .find(|&n| self.buffer.ends_with(&OPEN[..n]))
                .unwrap_or(0);
            let cut = self.buffer.len() - keep;
            let ready: String = self.buffer.drain(..cut).collect();
            self.text(&ready, &mut out);
            return out;
        }
    }

    /// At the end: (remaining content, tool calls). A block cut off by the end of generation
    /// is parsed as it stands.
    pub fn finish(&mut self) -> (String, Vec<ToolCall>) {
        let mut out = String::new();
        let rest = std::mem::take(&mut self.buffer);
        if self.in_call {
            self.in_call = false;
            let body = &rest[OPEN.len()..];
            if let Some(call) = parse_block(body, &self.tools) {
                self.calls.push(call);
                if !self.sent {
                    self.held_ws.clear();
                }
            } else {
                self.text(&rest, &mut out);
            }
        } else {
            self.text(&rest, &mut out);
        }
        let ws = std::mem::take(&mut self.held_ws);
        if self.calls.is_empty() {
            out.push_str(&ws);
        }
        (out, std::mem::take(&mut self.calls))
    }
}
