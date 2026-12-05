---
title: API
parent: HTTP API
nav_order: 1
---

Every route of `bellows serve` 0.2.0, following [openapi.yaml](openapi.yaml) (OpenAPI 3.1). Requests and responses are JSON unless noted. The examples are real responses captured on lorien: generation from `bellows serve Qwen/Qwen2.5-0.5B-Instruct --served-model-name qwen-small --enable-auto-tool-choice --tool-call-parser hermes`, embeddings and classification from the servers named in their sections.

## Errors

Every error is OpenAI's error object with vLLM's top-level copies of its fields:

```json
{"error":{"message":"The model `other` does not exist.","type":"NotFoundError","param":null,"code":404},"object":"error","message":"The model `other` does not exist.","type":"NotFoundError","code":404}
```

| Status | `type` | When |
|---|---|---|
| 400 | `BadRequestError` | Malformed JSON or fields (`` `temperature` must be a number ``, ...), unsupported options, a prompt too long for `max_model_len`, a route the served task does not offer, a request the engine refuses (e.g. more than the KV cache holds). |
| 404 | `NotFoundError` | `model` is given and is neither the served model name nor its `root`. |
| 413 | `BadRequestError` | The request body is over 64 MiB. |
| 500 | `InternalServerError` | The engine thread is gone or did not take the request, or a forward pass failed (`forward pass failed: ...`; the engine keeps running). |
| 503 | `ServiceUnavailableError` | The engine stopped after a GPU error (`the GPU is unusable: ...`, also for requests that were running when it happened), or more than `--max-pending-requests` requests are pending. |

Field type checks treat `null` as absent. Unknown fields are ignored.

## info

### GET /health, GET /ping

Liveness and readiness. `200` with an empty body while the engine runs; `503` (`the engine has stopped (GPU error)`) after a GPU hang or device loss, until the process exits with code 70.

### GET /version

```json
{"version":"0.2.0"}
```

The `bellows-server` crate version.

### GET /v1/models

The one served model.

```json
{"object":"list","data":[{"id":"qwen-small","object":"model","created":1796390222,"owned_by":"bellows","root":"Qwen/Qwen2.5-0.5B-Instruct","parent":null,"max_model_len":4096,"permission":[]}]}
```

| Field | Value |
|---|---|
| `id` | `--served-model-name`, default the model argument as given. |
| `created` | Unix time the server started. |
| `root` | The model directory or file when the argument was a path, else the Hub id. Requests may name it in `model` too. |
| `max_model_len` | The effective `--max-model-len`. |

### GET /metrics

Prometheus text format (`content-type: text/plain; version=0.0.4`) with vLLM's metric names; the full list is in [Operations](operations.md#metrics).

```text
# HELP vllm:num_requests_running Requests being computed.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="qwen-small"} 0
```

## generate

Chat and completions share the sampling and stopping fields below. Omitted fields take the model's `generation_config.json` defaults (with `--generation-config auto`, the default) or neutral defaults (temperature 1, top-p 1, no top-k).

### Shared fields

| Field | Type | Default | Meaning and checks |
|---|---|---|---|
| `model` | string | - | Optional. If given, the served name or `root`, else `404`. |
| `temperature` | number | config | `0` is greedy. Negative: `400 temperature must be non-negative`. |
| `top_p` | number | config | In (0, 1], else `400 top_p must be in (0, 1]`. |
| `top_k` | integer | config | Negative (vLLM's `-1`) turns it off. |
| `min_p` | number | config | In [0, 1]. |
| `repetition_penalty` | number | config | Positive. |
| `presence_penalty`, `frequency_penalty` | number | 0 | OpenAI penalties. |
| `seed` | integer | none | Any 64-bit integer, negative included (as vLLM). Choice `i` samples with `seed + i`. |
| `max_tokens` | integer ≥ 1 | the room left | Prompt plus `max_tokens` must fit `max_model_len`, else `400`. |
| `max_completion_tokens` | integer ≥ 1 | - | Wins over `max_tokens`. |
| `min_tokens` | integer | 0 | Until this many tokens are out, EOS (unless `ignore_eos`) and `stop_token_ids` are never sampled and `stop` strings are not looked for (vLLM). Not applied to the end of structured output. |
| `stop` | string or list | none | Stop strings; the output ends before the match, `finish_reason` `stop`. |
| `stop_token_ids` | list of integers | none | Extra end tokens. |
| `ignore_eos` | boolean | false | Keep generating past end tokens. |
| `skip_special_tokens` | boolean | true | Drop special tokens from the text. |
| `n` | integer | 1 | Choices, 1 to 16. |
| `stream` | boolean | false | Server-sent events instead of one JSON body. |
| `stream_options.include_usage` | boolean | false | A last chunk with `choices: []` and `usage`. |
| `response_format` | object | `text` | Structured output: `{"type": "json_object"}` (any JSON object) or `{"type": "json_schema", "json_schema": {"schema": {...}}}`. Other types: `400`. |
| `guided_json` | schema or its JSON text | - | vLLM's structured output (also `structured_outputs.json`). |
| `guided_choice` | list of strings | - | The output is exactly one of the strings (also `structured_outputs.choice`). |
| `guided_regex`, `guided_grammar` | - | - | Refused: `400 ... is not supported (JSON schemas and choices are)`. |

Which JSON Schema keywords structured output supports: [bellows-guide](../crates/bellows-guide/index.md). Constrained decoding starts after `</think>` when a reasoning parser is on and the prompt has not already closed the reasoning block.

### POST /v1/chat/completions

Renders `messages` with the model's chat template and generates. Task Generate only (`400 this model serves embeddings only (/v1/embeddings)` or `this model is a cross-encoder: use /rerank or /score` otherwise). A model without a chat template answers `400 this model has no chat template; use /v1/completions`.

Additional fields:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `messages` | list | required | Each needs a `role`. `content` is a string or a list of parts: `text` parts are joined with newlines; `image_url` / `image` parts only with a loaded vision encoder (else `400 content part ... is not supported (text-only model)`). |
| `tools` | list | none | OpenAI function tools, passed to the template. |
| `tool_choice` | string or object | `auto` | `auto` parses tool calls from the output, hermes JSON or Qwen3-Coder XML in `<tool_call>` blocks (needs `--enable-auto-tool-choice --tool-call-parser hermes` or `qwen3_coder`, else `400 "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`); `none`; `required` constrains the output to a list of calls; `{"type": "function", "function": {"name": ...}}` constrains it to that tool's arguments. |
| `logprobs` | boolean | false | Per-token log probabilities. |
| `top_logprobs` | integer | 0 | Alternatives per token (needs `logprobs: true`), at most 20. |
| `add_generation_prompt` | boolean | true | Append the assistant prompt. |
| `continue_final_message` | boolean | false | Continue the last message (the render is cut after its content); not with `add_generation_prompt: true`. |
| `chat_template_kwargs` | object | none | Extra template variables, e.g. `{"enable_thinking": false}`. |

Images: only base64 `data:` URLs (PNG, JPEG, GIF, WebP); `http(s)` URLs are refused. The number of images must match the image placeholders the template leaves.

Request:

```json
{"model":"qwen-small","messages":[{"role":"user","content":"Say hello in three words."}],"max_tokens":12,"temperature":0}
```

Response:

```json
{"id":"chatcmpl-6b12bd4e000000","object":"chat.completion","created":1796390223,"model":"qwen-small","choices":[{"index":0,"message":{"role":"assistant","content":"Hello! How can I help you today?","tool_calls":[]},"logprobs":null,"finish_reason":"stop","stop_reason":null}],"usage":{"prompt_tokens":35,"completion_tokens":10,"total_tokens":45}}
```

* `message.reasoning_content` is present when the server runs `--reasoning-parser` (`null` when there was no reasoning). With `--reasoning-budget N` reasoning ends after N tokens with the `--reasoning-budget-message` (if set), and the answer follows.
* `message.content` is `null` when the answer is only tool calls.
* `finish_reason`: `stop` (end token or stop string), `length` (`max_tokens`), `tool_calls` (parsed or `required` calls; a named `tool_choice` keeps `stop`, as vLLM).

A tool call (request with `tools` describing `get_weather`):

```json
{"id":"chatcmpl-6b12bd4e000003","object":"chat.completion","created":1796390228,"model":"qwen-small","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"chatcmpl-tool-6b12bd4e000004","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}}]},"logprobs":null,"finish_reason":"tool_calls","stop_reason":null}],"usage":{"prompt_tokens":159,"completion_tokens":20,"total_tokens":179}}
```

Streaming (`"stream": true, "stream_options": {"include_usage": true}`): `text/event-stream`, one `data:` line per chunk. The first chunk of each choice carries the role, the last its `finish_reason`; tool calls come in one delta with `index` fields at the end; logprobs travel with the chunk of their tokens.

```text
data: {"id":"chatcmpl-6b12bd4e000002","object":"chat.completion.chunk","created":1796390228,"model":"qwen-small","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-6b12bd4e000002","object":"chat.completion.chunk","created":1796390228,"model":"qwen-small","choices":[{"index":0,"delta":{"content":"I"},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-6b12bd4e000002","object":"chat.completion.chunk","created":1796390228,"model":"qwen-small","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"length"}]}

data: {"id":"chatcmpl-6b12bd4e000002","object":"chat.completion.chunk","created":1796390228,"model":"qwen-small","choices":[],"usage":{"prompt_tokens":34,"completion_tokens":4,"total_tokens":38}}

data: [DONE]
```

Closing the connection aborts the request. An error mid-stream is sent as `data: {"error": {"message", "type", "code"}}` with the status it would have had (400, 500 or 503), then the usage chunk (if asked) and `[DONE]`.

### POST /v1/completions

Completes a raw prompt. Task Generate only.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `prompt` | string, `[string]`, or token ids | required | One prompt; a list of several strings is refused. |
| `echo` | boolean | false | Prepend the prompt text to the output (not with `logprobs`: `400 echo with logprobs (prompt logprobs) is not supported`). |
| `logprobs` | integer | none | Alternatives per token, at most 20. |
| `add_special_tokens` | boolean | true | Encode a string prompt with the tokenizer's special tokens (BOS). |

```json
{"prompt":"The capital of France is","max_tokens":4,"temperature":0}
```

```json
{"id":"cmpl-6b12bd4e000001","object":"text_completion","created":1796390223,"model":"qwen-small","choices":[{"index":0,"text":" Paris. It was","logprobs":null,"finish_reason":"length","stop_reason":null}],"usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}
```

With `logprobs`, each choice has `{tokens, token_logprobs, top_logprobs, text_offset}`; `-inf` is clamped to `-9999`. Streaming works as for chat, with `object: text_completion` chunks carrying `text`.

Context errors:

```json
{"error":{"message":"This model's maximum context length is 4096 tokens. However, you requested 100000 tokens (1 in the input, 99999 for the completion). Please reduce the length of the input or the completion.","type":"BadRequestError","param":null,"code":400},"object":"error","message":"...","type":"BadRequestError","code":400}
```

## tokens

### POST /tokenize

| Field | Type | Default | Meaning |
|---|---|---|---|
| `prompt` | string | - | Text to encode. |
| `messages` | list | - | Chat messages, rendered with the template first (instead of `prompt`). |
| `add_generation_prompt` | boolean | true | With `messages`. |
| `add_special_tokens` | boolean | true with `prompt`, false with `messages` | |
| `chat_template_kwargs` | object | none | With `messages`. |

```json
{"prompt":"Hello world"}
```

```json
{"count":2,"max_model_len":4096,"tokens":[9707,1879]}
```

### POST /detokenize

`{"tokens": [ids]}` → `{"prompt": "<text>"}`, special tokens kept. An id past the vocabulary is `400 token id <id> is out of range`.

```json
{"prompt":"Hello world"}
```

## embed

### POST /v1/embeddings

Task Embed only (start with `--runner pooling --convert embed` or `--task embed`). Last-token pooling, L2-normalised.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `input` | string, list of strings, token ids, or list of token-id lists | required | Every input must have 1 to `max_model_len` tokens. Strings are encoded with special tokens. |
| `encoding_format` | `float` or `base64` | `float` | `base64`: little-endian f32 bytes (what the OpenAI SDK asks for by default). |
| `dimensions` | integer | full | Keep the first N values, then normalise (Matryoshka models). |
| `model` | string | - | As for chat. |

Served as `bellows serve Qwen/Qwen3-Embedding-0.6B --runner pooling --convert embed --served-model-name qwen3-embedding`; `dimensions: 4` keeps the example short:

```json
{"model":"qwen3-embedding","input":["first text","second text"],"dimensions":4}
```

```json
{"id":"embd-6b12bda3000000","object":"list","created":1796390308,"model":"qwen3-embedding","data":[{"object":"embedding","index":0,"embedding":[-0.24635198712348938,-0.4111038148403168,-0.14602218568325043,-0.865437388420105]},{"object":"embedding","index":1,"embedding":[-0.44695305824279785,-0.6859146356582642,-0.15644323825836182,-0.5525211095809937]}],"usage":{"prompt_tokens":6,"total_tokens":6,"completion_tokens":0}}
```

On a generation server the route answers `400 this model does not serve embeddings (start it with --task embed)`.

## classify

Cross-encoders (XLM-RoBERTa / BERT classifiers with one label, such as `BAAI/bge-reranker-v2-m3`). The relevance of a pair is the sigmoid of the classifier's logit, as vLLM's score and rerank. On other servers the routes answer `400 this model is not a cross-encoder (start it with --runner pooling --convert classify)`.

### POST /rerank (also /v1/rerank, /v2/rerank)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `query` | string | required | |
| `documents` | list of strings or `{"text": ...}` objects (a single one is accepted) | required | |
| `top_n` | integer | all | `0` also means all. |
| `return_documents` | boolean | true | Include `document.text` in each result. |
| `truncate_prompt_tokens` | integer | none | Cut each pair to this many tokens (the end of the document goes, the closing token stays); without it a pair longer than `max_model_len` is a `400`. |
| `model` | string | - | As for chat. |

```json
{"query":"what is bellows?","documents":["Bellows is an inference engine.","Bellows blow air into a forge."],"top_n":1}
```

Served as `bellows serve BAAI/bge-reranker-v2-m3 --served-model-name bge-reranker-v2-m3`:

```json
{"id":"rerank-6b12bda3000000","model":"bge-reranker-v2-m3","usage":{"total_tokens":35},"results":[{"index":0,"relevance_score":0.9966384172439575,"document":{"text":"Bellows is an inference engine."}}]}
```

### POST /score (also /v1/score)

| Field | Type | Meaning |
|---|---|---|
| `text_1` | string or list | One text scored against every `text_2`, or a list as long as `text_2` (pairwise). Other lengths: `400`. |
| `text_2` | string or list | |
| `truncate_prompt_tokens` | integer | As for rerank. |

```json
{"text_1":"what is bellows?","text_2":["Bellows is an inference engine.","Bellows blow air into a forge."]}
```

```json
{"id":"score-6b12bda3000001","object":"list","created":1796390307,"model":"bge-reranker-v2-m3","data":[{"index":0,"object":"score","score":0.9966384172439575},{"index":1,"object":"score","score":0.40408021211624146}],"usage":{"prompt_tokens":35,"total_tokens":35,"completion_tokens":0}}
```
