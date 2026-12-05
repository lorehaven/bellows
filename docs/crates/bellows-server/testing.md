---
title: Testing
parent: bellows-server
grand_parent: Crates
nav_order: 5
---

## Running the tests

```bash
cargo test --release -p bellows-server
```

Result on 2026-12-04 (lorien): 4 unit tests and 14 end-to-end tests passed.

**Model files.** The end-to-end tests (`tests/server.rs`) need the Qwen3-1.7B **tokenizer and chat template** (and, for `images_reach_the_model`, Qwen3.5-0.8B's tokenizer, template and `config.json`) from the Hugging Face cache (`bellows_model::resolve("Qwen/Qwen3-1.7B")`: `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`). No weights are loaded and no GPU is used. When the files are absent, each test prints `skipped: Qwen/Qwen3-1.7B is not available` and **returns early and passes**, unless `BELLOWS_REQUIRE_MODELS` is set (then it fails).

### The scripted model

`Scripted` implements `bellows_engine::Model` without a GPU. It simulates a paged KV cache (each row writes its token into the slot its block table names and reads the sequence back), then emits the next token of a script after the longest script prefix the sequence ends with, and EOS (`<|im_end|>`, 151645) when the script is done. `Fixture::say(text)` sets the script from the tokenizer's encoding of `text`. Hidden states are `[sum of tokens, 1]`. The server runs on `127.0.0.1:0` through `serve_on` with `std::future::pending()` as the shutdown future, and the tests talk raw HTTP/1.1 over `TcpStream` (with a small chunked-encoding decoder for SSE).

| Test | Checks |
|---|---|
| `info_endpoints` | `/health` 200, `/v1/models` (`id`, `max_model_len`), `/metrics` contains `vllm:num_requests_running{model_name="qwen"} 0`, `/tokenize` and `/detokenize` round trip, unknown path 404 |
| `rerank_and_score` | `Task::Classify` with a one-logit fake: `/rerank` order, `top_n`, scores (the sigmoid of the fake's logit) and documents; `/score` one-to-many; mismatched `text_1`/`text_2` 400; a generation route 400; the `stop` success series counts the 6 pairs |
| `busy_and_lost_device_give_503` | `max_pending: 2` with the engine held: a third request gets 503 `the server is busy (2 requests pending)`, the two held ones finish; then a simulated device loss: the request in flight, a later chat request and `/health` answer 503 |
| `shutdown_lets_a_running_stream_finish` | the `serve_on` shutdown future fires during a stream: the stream still ends with `data: [DONE]`; a new request is not served |
| `images_reach_the_model` | with Qwen3.5-0.8B's tokenizer, template and vision config: a `data:` URL PNG (64 x 48, encoded by quench-image) reaches the model's `prepare_images` with the grid `preprocess` gives; the prompt grows by the image's pad tokens plus the vision start/end markers; a non-`data:` URL and more images than `max_images` are 400 and reach no model; an image for the text-only fixture is 400 |
| `a_client_that_goes_away_stops_its_stream` | a streamed completion whose client closes the socket after the first bytes stops: nothing running or waiting soon after, fewer than half the tokens generated |
| `reasoning_is_cut_at_the_budget` | Qwen3.5's template with `enable_thinking: true` (the prompt opens the block): without a budget the reasoning and answer are split; with budget 3 the reasoning is the first three tokens and the message; with 0 there is none |
| `chat_completion_with_reasoning_and_usage` | `<think>` split into `reasoning_content`, `finish_reason`, usage counts, `max_tokens` -> `length`, `n` choices |
| `tool_calls_are_parsed` | hermes calls -> `tool_calls`, `content: null`, `finish_reason: tool_calls`; streamed: no markup in content, indexed `tool_calls` delta |
| `streaming_chat_and_completions` | SSE chunks, the first carries `role: assistant`, multi-byte text arrives intact, `include_usage`, `[DONE]`; completions plain and streamed |
| `errors_look_like_openai` | 404 for an unknown model, 400 for a too-long prompt, empty messages, bad `logprobs`, invalid JSON, embeddings on a generation model |
| `embeddings` | L2-normalised vectors, indexes, `base64` encoding (`[1.0]` -> `AACAPw==`), chat refused on an embedding server |
| `logprobs_chat_and_completions` | chat `logprobs`/`top_logprobs` (values, ties to the lower id, `bytes`), completions `tokens`/`text_offset`/`top_logprobs`, streamed logprobs, limits |
| `continue_final_message_and_echo` | `continue_final_message` continues the last assistant message; with `add_generation_prompt: true` it is a 400; completions `echo` plain and streamed |
| `structured_output_and_forced_tool_calls` | a fitting output passes unchanged; prose is steered into JSON; `guided_choice`; named tool choice (arguments, `finish_reason: stop`, streamed as one `tool_calls` delta); `required`; `pattern` and an unknown tool name refused |

Unit tests in `src/handlers.rs`: `base64_f32` known values; the base64 decoder (standard and URL alphabets, whitespace, invalid input); image placeholder expansion; image URL order and the refusal of non-`data:` URLs.

The fake model (`Scripted`) can be held (`gate`), slowed (`Setup::delay`) and made to lose its device (`lost`); `Setup::max_pending` sets the handle's cap.

Not covered: images end to end (needs the vision encoder; checked by hand against HF, see [bellows-model](../bellows-model/testing.md)), `GenerationDefaults::from_model_dir` with a real `generation_config.json` beyond what the Qwen3 cache provides.

## Testing code built on the crate

Follow `tests/server.rs`: a fake `Model` behind `EngineHandle::spawn`, a real tokenizer (any `tokenizer.json`) and template, `serve_on` on `127.0.0.1:0`, and plain HTTP requests. See [Usage: serve a test model](usage.md#2-serve-a-test-model-on-an-ephemeral-port). To test back-pressure, spawn the engine with `HandleOptions { max_pending: 1, .. }` and a model whose `forward` sleeps; to test the stopped-engine path, use a model whose `forward` fails and whose `device_lost` is true, then expect 503 on `/health`.
