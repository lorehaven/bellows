---
title: Usage
parent: bellows-chat
grand_parent: Crates
nav_order: 1
---

Each section has a goal, the code, the effect, and the pitfalls. Examples marked as checked were run against the crate (in a scratch program, or they are copied from `tests/chat.rs`).

## 1. Render a model's chat template

Goal: the prompt text for an OpenAI-style `messages` list, from a model directory.

```rust
use std::path::Path;
use bellows_chat::template::ChatTemplate;
use quench_serde::json::parse;

let dir = Path::new("/models/Qwen3-1.7B");
let Some(template) = ChatTemplate::from_model_dir(dir)? else {
    panic!("a base model: no chat template; send raw prompts instead");
};
let messages = parse(r#"[
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "What is 2+2?"}
]"#).unwrap();
let mut kwargs = quench_serde::Map::new();
kwargs.insert("enable_thinking", quench_serde::Value::Bool(false));
let prompt = template.render(&messages, None, true, Some(&kwargs))?;
// Qwen3: "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n
//         <|im_start|>assistant\n<think>\n\n</think>\n\n"
# Ok::<(), bellows_chat::template::Error>(())
```

Effect: `chat_template.jinja` is used if present, otherwise `chat_template` in `tokenizer_config.json` (a string, or the entry named `"default"` of a list). `bos_token` and `eos_token` come from `tokenizer_config.json` (a string or `{"content": ...}`). The expected text is the second case of `tests/data/qwen3_template_cases.json`.

Pitfalls:

* `Ok(None)` means "no template", not an error. A missing or unparsable `tokenizer_config.json` is treated as empty (no BOS/EOS, no template from it); only a template that does not compile is an `Err`.
* Keys in `extra` (the request's `chat_template_kwargs`) are inserted **after** the standard variables, so a kwarg named `messages`, `tools`, `add_generation_prompt`, `bos_token` or `eos_token` replaces it.
* `strftime_now(fmt)` formats the current time in **UTC** (Python's would use local time); the common codes are supported, see [Internals](internals.md#chat-template-rendering). Without an argument: `%d %b %Y` (`04 Dec 2026`).

## 2. Render tools and tool-call history

Goal: pass `tools` and earlier assistant tool calls; the template sees the same structure Jinja2 would.

```rust
use bellows_chat::template::ChatTemplate;
use quench_serde::json::parse;

let template = ChatTemplate::new(include_str!("qwen3.jinja"), "", "<|im_end|>")?;
let as_string = parse(r#"[{"role":"user","content":"x"},
    {"role":"assistant","content":"","tool_calls":[{"type":"function",
     "function":{"name":"f","arguments":"{\"a\": 1}"}}]}]"#).unwrap();
let as_object = parse(r#"[{"role":"user","content":"x"},
    {"role":"assistant","content":"","tool_calls":[{"type":"function",
     "function":{"name":"f","arguments":{"a":1}}}]}]"#).unwrap();
let a = template.render(&as_object, None, false, None)?;
assert_eq!(a, template.render(&as_string, None, false, None)?);
assert!(a.contains(r#"{"name": "f", "arguments": {"a": 1}}"#));
# Ok::<(), bellows_chat::template::Error>(())
```

Effect (checked: test `tool_call_arguments_given_as_strings_are_parsed`): OpenAI clients send `function.arguments` as a JSON **string**; before rendering, every such string that parses as JSON is replaced by the parsed value, because templates expect a mapping. The template's `tojson` then writes it with Python's separators (`", "` and `": "`).

Pitfalls: an `arguments` string that is not valid JSON is passed through as a string. `tools: null` is treated as absent (the variable is not defined), so `{% if tools %}` behaves as in Jinja2.

## 3. Detokenise a token stream

Goal: text deltas from token ids as the engine produces them, never cutting a UTF-8 character.

```rust
use bellows_chat::detok::Detokenizer;
use bellows_tokenizer::Tokenizer;

fn stream(tokenizer: &Tokenizer, tokens: &[u32]) -> String {
    let mut detok = Detokenizer::new(true);          // skip special tokens
    let mut out = String::new();
    for &t in tokens {
        out.push_str(&detok.push(tokenizer, t));     // may be "" while a character is incomplete
    }
    out.push_str(&detok.finish());                   // an incomplete tail becomes U+FFFD
    out
}
```

Effect: each token's bytes (from `Tokenizer::decode_bytes`) are appended to a buffer; the longest valid UTF-8 prefix is released. An emoji split over two byte-level tokens comes out whole with the second token.

Pitfalls:

* Bytes that are invalid UTF-8 (not merely incomplete) come out as U+FFFD, one per bad sequence; an incomplete character after them keeps waiting.
* For SentencePiece tokenizers no leading-space strip is applied (that strip only happens in `Tokenizer::decode`), so a continuation that starts with `▁word` yields `" word"`. This is what a continuation of a prompt should look like.
* `skip_special` only drops added tokens marked `special`; non-special added tokens are emitted.

## 4. Apply OpenAI `stop` strings

Goal: stop output at the first stop string, without ever emitting part of one.

```rust
use bellows_chat::stop::StopMatcher;

let mut m = StopMatcher::new(vec!["STOP".into(), "\n\n".into()]);
let mut out = String::new();
for piece in ["Hello ", "wor", "ld S", "TO", "P and more"] {
    out.push_str(&m.push(piece));
}
assert!(m.stopped());
assert_eq!(out, "Hello world ");

let mut m = StopMatcher::new(vec!["STOP".into()]);
assert_eq!(m.push("a S"), "a ");   // "S" could start "STOP": held
assert_eq!(m.push("x"), "Sx");     // it did not: released
assert_eq!(m.push("ST"), "");
assert_eq!(m.finish(), "ST");      // end of generation: the held tail is released
```

Effect (checked: test `stop_strings_hold_back_partial_matches`): text is released as soon as it cannot be the start of any stop string. The stop string and everything after it are dropped, as OpenAI does.

Pitfalls: after a match every later `push` and `finish` returns `""`; the caller must also abort generation (bellows-server stops the engine request when `stopped()` turns true). Empty stop strings are ignored.

## 5. Split `<think>` reasoning from content

Goal: `reasoning_content` and `content` as vLLM's `qwen3` (output may open with `<think>`) or `deepseek_r1` (the prompt already opened the block) parsers produce them.

```rust
use bellows_chat::reasoning::{self, ReasoningStream};

// Whole text.
assert_eq!(reasoning::split("<think>\nplan\n</think>\n\nanswer", false), (Some("plan".into()), "answer".into()));
assert_eq!(reasoning::split("plan</think>answer", true), (Some("plan".into()), "answer".into()));
assert_eq!(reasoning::split("just text", false), (None, "just text".into()));

// Streaming.
let mut s = ReasoningStream::default();          // = ReasoningStream::new(false)
let (mut r, mut c) = (String::new(), String::new());
for piece in ["<think>", "a b", " c</th", "ink>\n\nfinal", " words"] {
    let d = s.push(piece);
    r.push_str(&d.reasoning);
    c.push_str(&d.content);
}
assert_eq!((r.as_str(), c.as_str()), ("a b c", "final words"));
```

Effect (checked: test `think_blocks`): newlines right after `<think>` and right after `</think>` are dropped. Output that does not start (after leading whitespace) with `<think>` is plain content when `starts_inside` is false.

Pitfalls: newlines at the end of the reasoning are held until something other than `</think>` follows, so they arrive late (or never, when `</think>` comes). With `starts_inside = true`, text that never reaches `</think>` is all reasoning. Streamed and `split` results are equal.

## 6. Parse hermes tool calls

Goal: the tool calls in a finished completion, and streamed content that never shows the markup.

```rust
use bellows_chat::tools::{ToolStream, parse_hermes};

let text = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Kraków\"}}\n</tool_call>";
let (content, calls) = parse_hermes(text);
assert_eq!(content, "Let me check.");
assert_eq!(calls[0].name, "get_weather");
assert_eq!(calls[0].arguments, r#"{"city": "Kraków"}"#);   // JSON text, Python spacing

let mut s = ToolStream::default();
let mut streamed = String::new();
for piece in ["Sure", ". <tool", "_call>\n{\"name\": \"t\", ", "\"arguments\": {}}\n</tool_call>"] {
    streamed.push_str(&s.push(piece));
}
let (rest, calls) = s.finish();
assert_eq!((streamed.as_str(), rest.as_str(), calls[0].name.as_str()), ("Sure. ", "", "t"));
```

Effect (checked: test `hermes_tool_calls`): each `<tool_call>` block whose body is a JSON object with a string `name` becomes a `ToolCall`; `arguments` (or `parameters`) is kept as JSON text; a block that does not parse stays in the content.

Pitfalls: a call's markup is held until its `</tool_call>`, then dropped; text after it streams on. Whitespace is held until something else follows. Whitespace around a call collapses: whitespace is held until something else follows, the run right after a call is dropped, and once there is a call a run at the very start (before the first call) or at the very end is dropped. Without calls the content is the text unchanged. So `"x <call> y"` gives `"x y"`, and `"\n<call>\n"` gives `""`. The calls come only from `finish`.

## 7. Write JSON as Python does

Goal: the exact spelling HF templates produce with `tojson`, for prompts built outside a template.

```rust
use bellows_chat::json::python_dumps;
use quench_serde::json::parse;

let v = parse(r#"{"a": [1, 2.5, "ż"], "b": {}}"#).unwrap();
assert_eq!(python_dumps(&v, None), r#"{"a": [1, 2.5, "ż"], "b": {}}"#);
assert_eq!(python_dumps(&parse(r#"{"a":[1,2]}"#).unwrap(), Some(2)), "{\n  \"a\": [\n    1,\n    2\n  ]\n}");
```

Effect (checked in a scratch program): `", "` and `": "` separators (`","` between items when indenting), keys in insertion order, non-ASCII written as is (`ensure_ascii=False`), control characters as `\uXXXX` with lowercase hex.

## 8. A complete per-choice pipeline

Goal: what bellows-server does for every response choice: detokenise, apply stop strings, split reasoning, then hold back tool-call markup.

```rust
use bellows_chat::{detok::Detokenizer, reasoning::ReasoningStream, stop::StopMatcher, tools::ToolStream};
use bellows_tokenizer::Tokenizer;

struct Pipeline { detok: Detokenizer, stop: StopMatcher, reasoning: ReasoningStream, tools: ToolStream }

impl Pipeline {
    /// (reasoning delta, content delta) after one token.
    fn push(&mut self, tok: &Tokenizer, token: u32) -> (String, String) {
        let text = self.detok.push(tok, token);
        let text = self.stop.push(&text);
        let d = self.reasoning.push(&text);
        (d.reasoning, self.tools.push(&d.content))
    }
}
```

Effect: the order matters. Stop strings see raw model text (reasoning included), and tool markup is looked for only in content. At the end call `detok.finish()`, feed it through `stop.push`, append `stop.finish()`, push that through the reasoning stream, then `reasoning.finish()`, then `tools.finish()` for the calls; bellows-server's private `TextPipeline::finish` (`crates/bellows-server/src/output.rs`) does exactly this.

Pitfall: when `stop.stopped()` turns true the caller must abort the engine request itself; the matcher only drops text.
