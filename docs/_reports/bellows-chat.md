# Gap report: bellows-chat 0.1.0

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * Qwen3-Coder XML tool calls: `parse_tool_calls(text, tools)` and `ToolStream::new(tools)` read both forms; `parse_hermes` is `parse_tool_calls(text, &[])`.
> * `ReasoningStream` and `split` agree for any chunking: the stream holds newlines before `</think>` and drops them there; with `starts_inside` both drop a leading `<think>` (`reasoning_stream_agrees_with_split`).
> * Tool calls: whitespace around a call collapses (no double space); `ToolStream` parses each block at its `</tool_call>` and streams text after it; `parse_tool_calls` runs the stream, so both agree (`tool_call_whitespace_and_text_after_calls`).
> * `strftime_now` honours its format (Python codes, UTC; documented that Python would use local time).
> * `Detokenizer`: an invalid sequence becomes one U+FFFD and a valid incomplete character after it keeps waiting; `push_bytes` added for tests.
> * Tests for `from_model_dir`, `strftime_now`, `Detokenizer` and `python_dumps(indent)` (11 tests).
> * The internals page said only hermes calls are parsed; it now names both forms.

Written with the new pages under `docs/crates/bellows-chat/`. Sources checked: `crates/bellows-chat/src/*.rs`, `tests/chat.rs`, `Cargo.toml`, and `docs/plan.md` (author document, not changed). `cargo test --release -p bellows-chat`: 5 passed (2026-12-04).

## 1. Stale or wrong statements

There were no previous crate docs. Doc comments and `plan.md` against the code:

* `src/detok.rs:5-6` (`Detokenizer` doc): "Byte-level BPE tokens decode independently". True, but incomplete: SentencePiece tokenizers go through the same path (`Tokenizer::decode_bytes` maps `▁` and `<0xHH>`), and their leading-space strip is not applied in streaming. The doc does not mention SentencePiece.
* `docs/plan.md:102` ("Chat templates: A small Jinja subset interpreter ...") and the M1 milestone row at `plan.md:111` ("Jinja-subset chat templates"): the crate has no interpreter of its own; it uses `quench-template` (`src/template.rs:6`). `plan.md:148` (M1 "done") says this correctly.
* `src/template.rs:80-83`: `strftime_now` comment says "`%d %b %Y` is what Llama 3 asks for"; the function ignores its argument entirely, so any other format string a template passes is silently answered in this format. Not wrong, but undocumented in the API.

## 2. Undocumented in the code (now documented)

* `template::Error` and `ChatTemplate::new` have no doc comments.
* `ChatTemplate::render`: `extra` keys are inserted after the standard variables and override `messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token` (`src/template.rs:106-110`).
* `ChatTemplate::from_model_dir`: an unreadable/invalid `tokenizer_config.json` is silently treated as empty (`src/template.rs:47-50`); the error type is only produced for compile errors.
* `Detokenizer::new`, `StopMatcher::new`, `StopMatcher::stopped`, `ReasoningStream::new/push/finish`, `ToolStream::push` (behaviour detailed only in the struct docs or not at all).
* `StopMatcher::new` drops empty stop strings (`src/stop.rs:14`).
* `parse_hermes` accepts `"parameters"` as an alias of `"arguments"` and parses an unterminated final block (`src/tools.rs:27,47`).
* `ToolStream` has no constructor other than `Default`.
* `python_dumps` with `indent` uses `","` item separators (Python's behaviour); escape set and lowercase `\u00xx` hex.

## 3. Open questions and suspected bugs

* `src/reasoning.rs:101-112` vs `src/reasoning.rs:24`: `ReasoningStream` keeps newlines before `</think>` in the reasoning (`"<think>a\n</think>b"` streams reasoning `"a\n"`), `split` trims them (`"a"`). bellows-server re-trims only non-streamed responses (`crates/bellows-server/src/handlers.rs:710-711`), so streamed and non-streamed `reasoning_content` differ by trailing newlines. Checked in a scratch program.
* `src/reasoning.rs:15-18`: with `starts_inside = true`, `split` still strips a leading `<think>` if the model writes one, but `ReasoningStream::new(true)` starts in the reasoning state and keeps a literal `<think>` as reasoning text. The two disagree for models that repeat the tag.
* `src/tools.rs:40`: when calls are found, the content is `trim()`med but inner whitespace where a call was cut out is kept (`"x <tool_call>...</tool_call> y"` gives `"x  y"`, two spaces). Probably harmless.
* `src/tools.rs:64-68`: after the first `<tool_call>`, `ToolStream` buffers all later output (including plain text after `</tool_call>`), which then arrives only at `finish`. Deliberate simplification or a gap: a client streaming a response with text after a call sees that text only at the end.
* `src/template.rs:140-156`: `today()` uses UTC; a server in another time zone renders a different date near midnight than Python's `strftime` in local time would.
* `src/detok.rs:25-29`: an invalid UTF-8 sequence flushes the whole pending buffer lossily, including a valid incomplete character after it (if any). Edge case; no test.
* No test covers `from_model_dir`, `strftime_now`, `Detokenizer` or `python_dumps(indent)` within this crate.
