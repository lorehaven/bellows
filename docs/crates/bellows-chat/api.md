---
title: API reference
parent: bellows-chat
grand_parent: Crates
nav_order: 2
---

The crate root (`src/lib.rs`) declares six public modules and re-exports nothing; every item is reached through its module path (`bellows_chat::template::ChatTemplate`). `lib.rs` declares the modules alphabetically (`detok`, `json`, `reasoning`, `stop`, `template`, `tools`); this page orders them along the data flow instead: `template` (prompt), then `detok`, `stop`, `reasoning`, `tools` (output), then the `json` helper. Items inside a module are in source order. There are no macros, no `unsafe`, no feature gates and no `#[must_use]` attributes.

## Module `template`

HF chat templates (`src/template.rs`).

### `template::Error`

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error;      // "chat template: {0}"
impl std::error::Error for Error {}
```

The template failed to compile, or rendering failed. The `String` is the `quench-template` error text (`to_string()` of `quench_template::Error`). A `raise_exception("msg")` call in a template becomes an error whose text contains `msg`. `Display` prefixes `chat template: `; for example `raise_exception('boom')` displays as `chat template: invalid operation: boom (in chat:1)`, and a syntax error as `chat template: syntax error: ... (in chat:1)` (texts from `quench-template` 0.1.7, checked).

### `template::ChatTemplate`

```rust
pub struct ChatTemplate { /* env: quench_template::Environment, bos_token: String, eos_token: String */ }

impl std::fmt::Debug for ChatTemplate;   // ChatTemplate { eos_token: "...", .. }
```

A compiled chat template plus the BOS/EOS texts it is rendered with. Not `Clone`. It is `Send + Sync` (bellows-server keeps one inside an `Arc<Server>` shared across tokio tasks). Rendering takes `&self`, so one value serves concurrent requests.

#### `ChatTemplate::from_model_dir`

```rust
pub fn from_model_dir(dir: &Path) -> Result<Option<Self>, Error>
```

Reads a model directory:

1. `tokenizer_config.json` is read and parsed; if the file is missing or not valid JSON it counts as empty.
2. The template source is `chat_template.jinja` if that file can be read; otherwise `chat_template` in `tokenizer_config.json`: a string is the template; a list of `{"name", "template"}` objects gives the entry named `"default"`; anything else means no template.
3. `bos_token` and `eos_token` from `tokenizer_config.json`: a string, or an object's `"content"` string; otherwise `""`.

Returns `Ok(None)` when there is no template (base models), `Ok(Some(_))` when it compiled, `Err` when it does not compile (see [`new`](#chattemplatenew)).

#### `ChatTemplate::new`

```rust
pub fn new(source: &str, bos_token: &str, eos_token: &str) -> Result<Self, Error>
```

Compiles `source` in a fresh `quench_template::Environment` configured like HF `transformers`:

| Setting | Value |
|---|---|
| `trim_blocks` | on |
| `lstrip_blocks` | on |
| filter `tojson` | [`json::python_dumps`](#jsonpython_dumps) of the value; the optional `indent` argument (positional 0 or keyword `indent`, an unsigned integer) is passed through |
| function `raise_exception(msg)` | fails rendering with `ErrorKind::InvalidOperation` and `msg` (or the text `raise_exception` when no string is given) |
| function `strftime_now(fmt)` | the current time in UTC formatted with Python's `strftime` codes (`%Y %y %m %d %e %j %H %I %M %S %p %a %A %b %B %h %F %T %D %%`; others written as they stand); no argument: `%d %b %Y` |

The template is registered under the name `"chat"`. Errors: the compile error text of `quench-template`.

#### `ChatTemplate::render`

```rust
pub fn render(
    &self,
    messages: &Value,
    tools: Option<&Value>,
    add_generation_prompt: bool,
    extra: Option<&Map>,
) -> Result<String, Error>
```

Renders the template with these variables:

| Variable | Value |
|---|---|
| `messages` | `messages` after normalisation: when it is an array, every `tool_calls[].function.arguments` that is a string holding valid JSON is replaced by the parsed value; anything else is passed unchanged |
| `tools` | `tools`, only when it is `Some` and not `Value::Null` |
| `add_generation_prompt` | the flag |
| `bos_token`, `eos_token` | the texts given to `new` / read by `from_model_dir` |
| every key of `extra` | its value; inserted last, so it overrides the variables above |

`extra` is meant for the request's `chat_template_kwargs` (`enable_thinking` and the like). Content given as a list of parts is passed as it is; flattening parts to text is the caller's job (bellows-server does it). Errors: any render error, including `raise_exception`.

## Module `detok`

Streaming detokenisation (`src/detok.rs`).

### `detok::Detokenizer`

```rust
#[derive(Debug, Default)]
pub struct Detokenizer { /* pending: Vec<u8>, skip_special: bool */ }
```

Turns token ids into text as they arrive. `Default` is `new(false)`. Not `Clone`.

#### `Detokenizer::new`

```rust
pub fn new(skip_special: bool) -> Self
```

`skip_special`: leave out the text of added tokens marked special (passed to `Tokenizer::decode_bytes`).

#### `Detokenizer::push`

```rust
pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> String
```

Appends `tokenizer.decode_bytes(&[token], skip_special)` to the pending bytes and returns the new text:

* all pending bytes are valid UTF-8: all are returned;
* they end in an **incomplete** character: everything before it is returned, the partial character stays pending;
* they contain an **invalid** sequence: it becomes one U+FFFD and the bytes after it are treated the same way (valid text returned, an incomplete character at the end kept pending).

#### `Detokenizer::push_bytes`

```rust
pub fn push_bytes(&mut self, bytes: &[u8]) -> String
```

As `push`, with raw bytes instead of a token (for callers that decode themselves, and for tests).

Unknown ids decode to nothing (an empty string comes back). Never panics.

#### `Detokenizer::finish`

```rust
pub fn finish(&mut self) -> String
```

Returns whatever is pending (an incomplete character becomes U+FFFD) and clears it.

## Module `stop`

OpenAI `stop` strings over streamed text (`src/stop.rs`).

### `stop::StopMatcher`

```rust
#[derive(Debug, Default, Clone)]
pub struct StopMatcher { /* stops: Vec<String>, held: String, stopped: bool */ }
```

`Default` has no stop strings (everything passes through).

#### `StopMatcher::new`

```rust
pub fn new(stops: Vec<String>) -> Self
```

Empty strings in `stops` are dropped.

#### `StopMatcher::stopped`

```rust
pub fn stopped(&self) -> bool
```

True once a stop string has matched.

#### `StopMatcher::push`

```rust
pub fn push(&mut self, text: &str) -> String
```

Appends `text` to the held text and returns what is safe to emit:

* already stopped: `""`;
* no stop strings: everything held;
* some stop string occurs in the held text: the text before the **earliest** occurrence is returned, the rest is dropped and `stopped()` becomes true;
* otherwise the longest suffix of the held text that is a proper prefix of some stop string (cut at char boundaries) is kept back and the rest returned.

#### `StopMatcher::finish`

```rust
pub fn finish(&mut self) -> String
```

The held tail at the end of generation; `""` once stopped.

## Module `reasoning`

`<think>...</think>` reasoning, as vLLM's `--reasoning-parser qwen3` / `deepseek_r1` (`src/reasoning.rs`). The markers are the private constants `"<think>"` and `"</think>"`.

### `reasoning::split`

```rust
pub fn split(text: &str, starts_inside: bool) -> (Option<String>, String)
```

Splits a finished completion into `(reasoning, content)`.

* If `text` (after leading whitespace) starts with `<think>`, the block body follows it.
* Else if `starts_inside` (the prompt opened the block, as DeepSeek-R1 templates do), the whole `text` is the body.
* Else returns `(None, text)`.

With a body: if `</think>` occurs, reasoning is the text before it with newlines trimmed at both ends, content is the text after it with leading newlines trimmed. Without `</think>` (generation was cut off while thinking), reasoning is the body with leading newlines trimmed and content is `""`.

### `reasoning::Delta`

```rust
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Delta {
    pub reasoning: String,
    pub content: String,
}
```

A piece of streamed output; either field may be empty.

### `reasoning::ReasoningStream`

```rust
#[derive(Debug, Clone)]
pub struct ReasoningStream { /* held: String, state, after_close: bool, after_open: bool */ }

impl Default for ReasoningStream;   // = ReasoningStream::new(false)
```

Streaming state machine with three states: *start* (not yet known whether the output opens with `<think>`), *reasoning*, *content*.

#### `ReasoningStream::new`

```rust
pub fn new(starts_inside: bool) -> Self
```

Both begin in the start state. `starts_inside = true`: a leading `<think>` written by the model is dropped and anything else begins the reasoning (newlines at the very start are dropped); `false`: anything else begins the content.

#### `ReasoningStream::push`

```rust
pub fn push(&mut self, text: &str) -> Delta
```

Appends `text` and returns the reasoning and content that are certain now:

* start state: if the held text, after leading whitespace, starts with `<think>`, enter reasoning; if it is still a prefix of `<think>` (including empty), hold it and return nothing; otherwise switch to content (leading whitespace is kept in the content), or to reasoning when `starts_inside`.
* reasoning state: newlines right after `<think>` are dropped; text before `</think>` is reasoning; a tail that may be the start of `</think>` is held, and so are newlines before it; at `</think>` the held newlines are dropped and the state switches to content.
* content state: newlines right after `</think>` are dropped; everything else is content.

#### `ReasoningStream::finish`

```rust
pub fn finish(&mut self) -> Delta
```

Returns the held text: as reasoning when still in the reasoning state (or in the start state with `starts_inside`, a leading `<think>` and newlines dropped), as content otherwise.

## Module `tools`

Tool calls inside `<tool_call>` blocks, in either form the Qwen models write (`src/tools.rs`):

* hermes (Qwen2.5/3 and others): `<tool_call>\n{"name": "f", "arguments": {...}}\n</tool_call>`
* Qwen3-Coder XML: `<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>`

### `tools::ToolCall`

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// The arguments as JSON text (OpenAI sends them as a string).
    pub arguments: String,
}
```

### `tools::OPEN`, `tools::CLOSE`

```rust
pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";
```

### `tools::parse_hermes`

```rust
pub fn parse_hermes(text: &str) -> (String, Vec<ToolCall>)
```

`parse_tool_calls(text, &[])`: both forms, without tool schemas (so XML parameter values are all strings).

### `tools::parse_tool_calls`

```rust
pub fn parse_tool_calls(text: &str, tools: &[Value]) -> (String, Vec<ToolCall>)
```

Splits a finished completion into its content and calls. `tools` are the request's OpenAI tool definitions (`{"type": "function", "function": {...}}`, or the bare function objects). For each `<tool_call>` in order, the body runs to the next `</tool_call>` or, if there is none, to the end of the text (an unterminated call at the end of generation is still parsed). The trimmed body must parse as JSON with a string `"name"`; `arguments` is taken from `"arguments"`, else `"parameters"`: a string is kept verbatim, any other value is written with [`json::python_dumps`](#jsonpython_dumps) (no indent), and a missing key gives `"{}"`. A body that is not such JSON is tried as the XML form: it must be `<function=NAME>`, then any number of `<parameter=KEY>VALUE</parameter>`, then `</function>` and nothing else (whitespace aside). One leading and one trailing newline of each value are dropped. A value whose parameter has schema type `string`, or is not in the tool's `parameters.properties`, or whose tool is not in `tools`, stays text; any other type is parsed as JSON when it parses (`3`, `true`, `["a"]`) and kept as text otherwise. The arguments are written with `python_dumps`, keys in the order the model wrote them. A block that does not qualify as either form stays in the content, markup included (as vLLM's hermes parser). Text between and around calls is content. Whitespace around a call collapses: whitespace is held until something else follows, the run right after a call is dropped, and once there is a call a run at the very start (before the first call) or at the very end is dropped. Without calls the content is the text unchanged. So `"x <call> y"` gives `"x y"`, and `"\n<call>\n"` gives `""`. This runs a [`ToolStream`](#toolstoolstream) over `text`.

### `tools::ToolStream`

```rust
#[derive(Debug, Default, Clone)]
pub struct ToolStream { /* private fields */ }
```

Streaming companion of `parse_tool_calls`. `ToolStream::default()` has no tool schemas.

#### `ToolStream::new`

```rust
pub fn new(tools: Vec<Value>) -> Self
```

A stream whose `finish` types XML parameters by `tools`.

#### `ToolStream::push`

```rust
pub fn push(&mut self, text: &str) -> String
```

Returns content that is safe to stream. Held back: a tail that may be the start of `<tool_call>`, a block from `<tool_call>` until its `</tool_call>`, and trailing whitespace (see the whitespace rule under [`parse_tool_calls`](#toolsparse_tool_calls)). When a block is complete it is parsed: a call is kept for `finish`, a block that does not parse is returned as content.

#### `ToolStream::finish`

```rust
pub fn finish(&mut self) -> (String, Vec<ToolCall>)
```

At the end: `(remaining content, calls)`. A block still open (no `</tool_call>` before the end of generation) is parsed as it stands. Held whitespace is returned only when there are no calls.

## Module `json`

JSON text the way Python's `json.dumps(ensure_ascii=False)` writes it (`src/json.rs`).

### `json::python_dumps`

```rust
pub fn python_dumps(value: &Value, indent: Option<usize>) -> String
```

`json.dumps(value, ensure_ascii=False, indent=indent)`:

* `None`: separators `", "` and `": "`; empty arrays and objects are `[]` and `{}`.
* `Some(n)`: items on their own lines, indented `n` spaces per level, item separator `","`, key separator `": "`.
* Object keys in insertion order (`quench_serde::Map` order).
* Strings: `"` `\` `\n` `\r` `\t` `\b` `\f` escaped; other characters below U+0020 as `\u00XX` (lowercase hex); everything else, non-ASCII included, written as is.
* Numbers: as `quench_serde::json::to_string` writes them (integers plain, floats shortest round-trip; `1.0` stays `1.0`).
