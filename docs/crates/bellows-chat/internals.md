---
title: Internals
parent: bellows-chat
grand_parent: Crates
nav_order: 3
---

Design notes that matter to users: what the template renderer does beyond plain Jinja, and the exact behaviour and limits of the four streaming helpers.

## Chat template rendering

Templates are rendered by `quench-template` (see `quench-template` in the Quench book), not by a Jinja subset inside this crate. `ChatTemplate::new` sets up the environment the way HF `transformers` does in `apply_chat_template`:

* `trim_blocks` and `lstrip_blocks` on (a block tag's own line break and leading indentation vanish).
* `tojson` is replaced by `python_dumps`, because models were trained on Python's spelling (`{"a": 1, "b": [1, 2]}` with spaces), which differs from a compact writer.
* `raise_exception(msg)` aborts the render with an error carrying `msg`, as Jinja2's does in HF templates (for example "System message must be at the beginning").
* `strftime_now(fmt)` formats the system clock in **UTC** (days since the epoch converted with Howard Hinnant's civil-from-days algorithm) with Python's `strftime` codes `%Y %y %m %d %e %j %H %I %M %S %p %a %A %b %B %h %F %T %D %%`; any other code is written as it stands. With no argument it is `%d %b %Y`, the format Llama 3 templates ask for. Python would use local time; a server outside UTC renders a different date near midnight (containers usually run in UTC).

Everything else the template uses (loops, `namespace()`, `set ns.attr`, string methods, tests on undefined values) is whatever `quench-template` 0.1.7 supports. A template feature it lacks fails at `new` (compile) or at `render` with the engine's error text. The workspace's only template test is the Qwen3 template, rendered **byte-identical** to Jinja2 on the six cases of `tests/data/qwen3_template_cases.json` (plain chat; system prompt with `enable_thinking: false`; a past assistant turn whose `<think>` block the template strips; tools; a tool call followed by a tool response; a final assistant turn without a generation prompt).

Message normalisation before rendering (`normalise_messages`): only `tool_calls[].function.arguments` given as a JSON string is parsed into a value. Content given as a list of parts is not touched. Messages that are not objects, or a `messages` value that is not an array, are passed as they are.

## Incremental detokenisation

`Detokenizer` keeps a byte buffer. Per token it appends `Tokenizer::decode_bytes(&[token], skip_special)`: for byte-level BPE the token's characters mapped back to bytes, for SentencePiece the piece with `▁` turned into a space and `<0xHH>` byte tokens turned into the byte. Because every token decodes independently, no look-back over earlier tokens is needed. The release rule is "longest valid UTF-8 prefix", so a multi-byte character split across tokens is held until complete. Cost: O(token length) per token, plus a UTF-8 check of the (normally tiny) pending buffer.

Limits:

* The SentencePiece "strip the first leading space" rule is not applied. For generated text this matches what a client expects (a continuation keeps its leading space), but a stream that starts a fresh text yields one more leading space than `Tokenizer::decode` would.
* Each invalid byte sequence becomes one U+FFFD at once; text after it is released as usual, and an incomplete character after it keeps waiting.

## Stop strings

`StopMatcher` holds at most the longest proper prefix of any stop string that the held text ends with, so the latency it adds is bounded by the longest stop string. On every `push` it searches the whole held text for every stop string (`str::find`), then computes the held-back suffix by trying every proper prefix of every stop string: O(total stop length x held length) per push, which is small for typical stop lists. The earliest match over all stop strings wins. Matching is on text, after detokenisation, so a stop string that spans tokens is found.

## Reasoning (`<think>`)

Two styles, chosen by the caller (bellows-server maps `--reasoning-parser deepseek_r1` to `starts_inside = true`, and `qwen3` to `true` only when the rendered prompt ends inside an open `<think>` block, else `false`):

| Style | Output looks like | `starts_inside` |
|---|---|---|
| Qwen3 | `<think>\n...\n</think>\n\nanswer`, or just `answer` with `enable_thinking=false` | `false` |
| DeepSeek-R1, Qwen3 "thinking" releases | `...\n</think>\n\nanswer` (the template opened the block in the prompt) | `true` |

`split` (whole text) and `ReasoningStream` (streamed) give the same reasoning and content for any chunking (test `reasoning_stream_agrees_with_split`): newlines after `<think>`, before `</think>` (the stream holds them until something else follows) and after `</think>` are dropped, and with `starts_inside` a leading `<think>` written by the model is dropped by both.

The stream holds the first characters while they could still become `<think>` (including leading whitespace); the first character that rules it out flips the stream to content for good (`starts_inside = false`) or to reasoning (`true`). A `<think>` later in the output is plain text.

## Tool-call parsing

Two forms are read inside `<tool_call>` ... `</tool_call>`: hermes JSON, and the Qwen3-Coder XML form (`<function=NAME>` with `<parameter=KEY>` children, typed by the tool schemas; see [API](api.md#toolsparse_tool_calls)). Other vLLM parsers (`mistral`, `llama3_json`, `pythonic`, ...) do not exist here. The JSON body is parsed with `quench_serde::json::parse` after `trim()`; it must be an object with a string `name`. `arguments` may be an object (written back with Python spacing), a string (kept verbatim; not validated), or `parameters` (the name some models use). Unterminated blocks at the end of the text are parsed too.

`ToolStream` holds text from a possible `<tool_call>` to its `</tool_call>`, then parses the block: a call is kept for `finish`, a block that does not parse is released as content. Text after a call streams on. Whitespace around a call collapses: whitespace is held until something else follows, the run right after a call is dropped, and once there is a call a run at the very start (before the first call) or at the very end is dropped. Without calls the content is the text unchanged. So `"x <call> y"` gives `"x y"`, and `"\n<call>\n"` gives `""`. `parse_tool_calls` runs a `ToolStream` over the whole text, so streamed and non-streamed content are equal for any chunking (test `tool_call_whitespace_and_text_after_calls`). Calls themselves are returned by `finish` only.

## Thread safety

All types are plain data (`String`s, `Vec`s, enums) and are `Send + Sync`. `ChatTemplate` wraps a `quench_template::Environment` with registered closures; it is shared across threads by bellows-server, so it is `Send + Sync` too. The streaming helpers keep per-choice state and take `&mut self`: use one per stream.
