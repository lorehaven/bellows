---
title: Testing
parent: bellows-chat
grand_parent: Crates
nav_order: 4
---

## Running the tests

```bash
cargo test --release -p bellows-chat
```

Tests are in `tests/chat.rs` (10 tests) and one unit test in `src/template.rs` (`strftime_matches_python`, values from Python's `time.strftime` over `time.gmtime`); they need no model files, no GPU and no network. Result on 2026-12-04: 11 passed.

| Test | Checks |
|---|---|
| `qwen3_template_matches_jinja2` | the Qwen3 template (`tests/data/qwen3.jinja`) renders byte-identical to Jinja2 with HF's settings on the 6 cases of `tests/data/qwen3_template_cases.json` |
| `tool_call_arguments_given_as_strings_are_parsed` | `arguments` given as a JSON string and as an object render the same, with Python spacing |
| `stop_strings_hold_back_partial_matches` | partial stop strings are held and released; the stop string is cut off |
| `hermes_tool_calls` | two calls parsed; broken JSON stays content; `ToolStream` never streams the markup |
| `qwen3_coder_xml_tool_calls` | an XML call with string, integer, boolean and array parameters typed by the schema; a string parameter that looks like a number stays a string; streamed through `ToolStream::new`; hermes JSON still parsed; malformed XML stays content |
| `think_blocks` | `split` in both styles; `ReasoningStream` with a `</think>` split across pieces, with no `<think>`, and started inside |
| `reasoning_stream_agrees_with_split` | nine outputs (both styles, newlines around the markers, a literal `<think>` with `starts_inside`, cut off while thinking) streamed in pieces of 1 to 9 characters give what `split` gives |
| `tool_call_whitespace_and_text_after_calls` | whitespace collapsing around calls; text after a call streams before `finish`; every chunking of a text with two calls and a broken block equals `parse_hermes` |
| `detokenizer_releases_complete_utf8` | an incomplete character waits; an invalid byte becomes U+FFFD while the incomplete character after it waits; a cut-off tail becomes U+FFFD (through `Detokenizer::push_bytes`) |
| `python_dumps_with_indent` | `indent=2` and no indent against Python's `json.dumps(ensure_ascii=False)` |
| `template_from_a_model_dir` | no template is `None`; the `"default"` entry of a template list, `{"content": ...}` and string special tokens; `chat_template.jinja` wins; `strftime_now('%Y')` |

The test data was produced with Jinja2 and HF's settings (`trim_blocks`, `lstrip_blocks`, `tojson = json.dumps(ensure_ascii=False)`), per the header comment of `tests/chat.rs`.

Not covered by tests: `Detokenizer::push` with a real `Tokenizer` (bellows-server's end-to-end tests exercise it with the Qwen3 tokenizer).

## Testing code built on the crate

* Templates: keep reference renders from Jinja2 (Python: `jinja2.Environment(trim_blocks=True, lstrip_blocks=True)` with a `tojson` filter that calls `json.dumps(x, ensure_ascii=False)`) as JSON pairs `[input, expected]`, and compare byte for byte, as `qwen3_template_matches_jinja2` does.
* Streaming helpers: feed the same text in several different splits (one character at a time, split inside markers such as `</th` + `ink>`) and assert the concatenated output is identical; the helpers are pure and deterministic.
* `Detokenizer`: needs a real `bellows_tokenizer::Tokenizer` (`Tokenizer::from_file(&dir.join("tokenizer.json"))`); check that a multi-byte character split over tokens comes out once and whole.
