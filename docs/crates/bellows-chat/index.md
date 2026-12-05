---
title: bellows-chat
parent: Crates
nav_order: 1
has_children: true
permalink: /crates/bellows-chat/
---

`bellows-chat` (crate `bellows_chat`) turns chat requests into prompt text and generated tokens back into response text. It renders a model's Hugging Face chat template the way `transformers` does, detokenises a token stream without splitting a character, holds back text that may start an OpenAI `stop` string, splits `<think>...</think>` reasoning from content, and parses tool calls in the hermes format (`<tool_call>{json}</tool_call>`). It replaces the Python pieces vLLM uses for the same jobs (`transformers`' `apply_chat_template` with Jinja2, the incremental detokeniser, the `hermes` tool-call parser and the `qwen3` / `deepseek_r1` reasoning parsers). [bellows-server](../bellows-server/index.md) is its only user in the workspace.

* Version: `0.3.0`. Edition 2024. MSRV (`rust-version`) 1.90. License MIT.
* No Cargo features. The workspace lints set `unsafe_code = "forbid"`; the crate has no `unsafe`.
* No I/O except [`ChatTemplate::from_model_dir`](api.md#chattemplatefrom_model_dir), which reads two files, and the system clock (`strftime_now` in templates).
* Every public type implements `Debug` (workspace lint `missing_debug_implementations = "deny"`).

## Install

```toml
[dependencies]
bellows-chat = { version = "0.1", registry = "ennor" }   # in the workspace: { workspace = true }
```

## Dependencies

| Crate | Why |
|---|---|
| [bellows-tokenizer](../bellows-tokenizer/index.md) | `Tokenizer::decode_bytes`, used by the streaming detokeniser |
| `quench-serde` | `Value` / `Map` for messages, tools and template variables; JSON parsing of tool-call bodies and `tokenizer_config.json` |
| `quench-template` | the Jinja engine that renders chat templates (`Environment`, `trim_blocks`, `lstrip_blocks`, custom filters and functions) |

There are no dev-dependencies beyond these; the tests use the same crates.

## Modules

| Module | What it holds |
|---|---|
| [`template`](api.md#module-template) | `ChatTemplate`: load and render a chat template; its `Error` |
| [`detok`](api.md#module-detok) | `Detokenizer`: token ids to text as they stream |
| [`stop`](api.md#module-stop) | `StopMatcher`: OpenAI `stop` strings over streamed text |
| [`reasoning`](api.md#module-reasoning) | `split` and `ReasoningStream`: `<think>` blocks to `reasoning_content` |
| [`tools`](api.md#module-tools) | `parse_tool_calls` and `ToolStream`: tool calls, hermes JSON or Qwen3-Coder XML |
| [`json`](api.md#module-json) | `python_dumps`: JSON text spelled like Python's `json.dumps` |

## Where to go next

* [Usage](usage.md): worked examples, from rendering a prompt to a full streaming pipeline.
* [API reference](api.md): every public item.
* [Internals](internals.md): how templates are rendered, the detokeniser, stop strings, reasoning and tool-call parsing in detail, with their limits.
* [Testing](testing.md): what the tests cover and how to test code built on the crate.
* [bellows-server](../bellows-server/index.md) shows how the pieces are chained per response choice.

## Minimal example

```rust
use bellows_chat::template::ChatTemplate;
use quench_serde::json::parse;

let template = ChatTemplate::new(
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
     {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
    "",            // bos_token
    "<|im_end|>",  // eos_token
)?;
let messages = parse(r#"[{"role": "user", "content": "Hi!"}]"#).unwrap();
let prompt = template.render(&messages, None, true, None)?;
assert_eq!(prompt, "<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n");
# Ok::<(), bellows_chat::template::Error>(())
```

Checked in a scratch program against this crate version.
