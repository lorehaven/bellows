---
title: Commands
parent: bellows
grand_parent: Command-line tool
nav_order: 1
---

Every command of `bellows` 0.4.0 with every flag, taken from `crates/bellows/src/main.rs` and checked against the built binary's `--help`. Where `--help` says something the code does not do, the code is described and the difference is listed in the gap report.

## bellows devices

```text
bellows devices
```

Lists the Vulkan devices the loader reports, one line each, in the driver's order (the index is what `--device` and `BELLOWS_DEVICE` take). No flags.

Each line: index, name, `discrete` or `other`, the Vulkan API version, device-local memory in GiB, shared memory per workgroup in KiB, and the capabilities bellows checks: push descriptors, f16 arithmetic, int8 arithmetic, 16-bit/8-bit storage, the f16 cooperative-matrix shapes, the float8 (e4m3) cooperative-matrix shapes, bf16 cooperative matrices and integer dot products.

```text
$ bellows devices
0: AMD Radeon RX 7900 XTX (RADV NAVI31) (discrete, Vulkan 1.4.363, 24.0 GiB, 64 KiB shared, push descriptors: true, f16: true, int8: true, 16/8-bit storage: true/true, f16 matrix shapes: [[16, 16, 16]], fp8 matrix shapes: [], bf16: false, int dot: true)
1: AMD Ryzen 9 9950X 16-Core Processor (RADV RAPHAEL_MENDOCINO) (other, Vulkan 1.4.363, 42.5 GiB, 64 KiB shared, push descriptors: true, f16: true, int8: true, 16/8-bit storage: true/true, f16 matrix shapes: [], fp8 matrix shapes: [], bf16: false, int dot: true)
```

On ossiriand's RDNA4 card the first line reads `0: AMD Radeon AI PRO R9700 (RADV GFX1201) (discrete, Vulkan 1.4.363, 31.9 GiB, 64 KiB shared, ..., f16 matrix shapes: [[16, 16, 16]], fp8 matrix shapes: [[16, 16, 16]], bf16: true, int dot: true)`.

When no device is named, every command picks the first discrete GPU, else the first integrated GPU, else device 0. Push descriptors are required; the cooperative-matrix GEMM is used when the device has the f16 16x16x16 shape, otherwise matrix products use the matrix-vector kernels only. With the fp8 16x16x16 shape (RDNA4), FP8 checkpoints with per-channel or per-tensor scales also quantize their activations to e4m3 and run on the float8 matrix units (`BELLOWS_FP8_ACT=0` turns that off).

## bellows serve

```text
bellows serve [OPTIONS] [MODEL_TAG]
```

Loads a model and serves the OpenAI-compatible API until `SIGTERM` or `SIGINT`. The flags are `vllm serve`'s, with vLLM's defaults, so a command line forge builds for vLLM runs unchanged: flags bellows cannot honour fail at startup, flags that do not apply are accepted and ignored. The routes are described in the [HTTP API](../../server/index.md).

Startup prints, on standard error, the load line, then:

```text
INFO:     Started server process [<pid>]
bellows: serving <model> (Generate) on http://0.0.0.0:8000
INFO:     Application startup complete.
```

The two `INFO:` lines are uvicorn's (what vLLM prints): Switchboard and other tools watching for vLLM's readiness wait for them. The server is ready when `GET /health` answers `200`.

### Model and network

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `[MODEL_TAG]` | path or Hub id | - | The model (see [the model argument](index.md#the-model-argument)). |
| `--model <MODEL>` | path or Hub id | - | Same as the positional argument; wins when both are given. One of the two is required: `serve needs a model (positional or --model)`. |
| `--host <HOST>` | address | `0.0.0.0` | Address to bind. An IPv6 address is bracketed automatically. |
| `--port <PORT>` | `u16` | `8000` | Port to bind. |
| `--served-model-name <NAME>` | string | the model argument as given | The model name in `/v1/models` and the name requests must use. |

### Task selection

What the server does follows vLLM's flags. An encoder checkpoint (`config.json` `model_type` `xlm-roberta`, `roberta` or `bert`) is served as a classifier (`/rerank`, `/score`) unless told otherwise.

| Flag | Values | Effect |
|---|---|---|
| `--task <TASK>` | `generate`, `auto`, `embed`/`embedding`, `classify`/`score`/`rerank` | vLLM's older task flag. Anything else: `--task <t> is not supported`. |
| `--runner <RUNNER>` | `generate`, `auto`, `pooling` | `pooling` alone means embeddings (`Embed`), or classification for an encoder. Anything else: `--runner <r> is not supported`. |
| `--convert <CONVERT>` | `embed`, `classify`, `score`, `none`, `auto` | With `--runner pooling`: `embed` gives embeddings, `classify`/`score` a classifier. Others: `--convert <c> is not supported (embed, classify)`. |

The resulting task is one of:

* **Generate** (the default): `/v1/chat/completions`, `/v1/completions`, `/tokenize`, `/detokenize`.
* **Embed**: `/v1/embeddings` (last-token pooling, L2-normalised). `--max-num-batched-tokens` is raised to at least `--max-model-len`, so a whole input fits one step.
* **Classify**: `/rerank`, `/v1/rerank`, `/v2/rerank`, `/score`, `/v1/score`; the encoder is loaded instead of a decoder (`EncoderModel`), and `--max-model-len` is capped at the encoder's maximum length.

A decoder served with `--task classify` and an encoder served for generation are errors (`<model> is an encoder: serve it with --runner pooling --convert classify`).

### Memory and batching

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--max-model-len <N>` | `u32` | the model's `max_position_embeddings` (GGUF: `<arch>.context_length`) | Longest prompt plus output, in tokens. The KV cache must hold one sequence of this length or loading fails (`<n> KV blocks cannot hold one sequence of max_model_len <N>; lower --max-model-len or raise --gpu-memory-utilization`): long-context models usually need a smaller value. |
| `--gpu-memory-utilization <F>` | `f32` | `0.9` | Fraction of the device's memory bellows may allocate (weights, workspace, KV cache). |
| `--gpu-memory-reserve <GiB>` | `f32` | `1` | Device memory always left free for other processes (the desktop, other models), measured against what the driver reports they hold (`VK_EXT_memory_budget`). Must be a non-negative number. |
| `--max-num-seqs <N>` | `u32` | `256` | Sequences in one batch. For hybrid models (Qwen3.5) each sequence also holds a recurrent state; if `N` states do not fit, loading fails and names the largest value that does (`use --max-num-seqs <n> or less`). |
| `--max-num-batched-tokens <N>` | `u32` | `2048` | Tokens in one forward pass (prefill is chunked to this). |
| `--block-size <N>` | `u32` | `16` | Tokens per KV cache block. |
| `--num-gpu-blocks-override <N>` | `u32` | derived | Exact number of KV blocks instead of filling the remaining memory budget. |
| `--kv-cache-dtype <T>` | string | `auto` | `auto`, `float16`, `half`, `bfloat16`: f16 KV cache. `fp8`, `fp8_e4m3`: e4m3 with scale 1 (as vLLM without calibrated scales). Anything else is refused. |
| `--max-pending-requests <N>` | `usize` | `1024` | Requests queued or running at once; more get `503`. `0` means no limit. |

How these combine is described in [GPU memory and resource guards](../../guides/gpu-memory.md).

### GPU

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--device <D>` | index or name | the first discrete GPU | A Vulkan device index (see `bellows devices`), vLLM's `auto`, `cuda`, `rocm`, `gpu` (and `vulkan`) for the default GPU, or `cpu`. Anything else: `--device <D>: expected a device index, a GPU backend or cpu`. |
| `--cpu-threads <N>` | `usize` | `VLLM_CPU_OMP_THREADS_BIND`'s count, else one per physical core | Threads of the CPU backend (`--device cpu` only). One per physical core is faster than one per hardware thread. `0` is refused. |
| `--cpu-kv-cache-space <GiB>` | `f32` | `VLLM_CPU_KVCACHE_SPACE`, else `4` | RAM for the CPU backend's KV cache (bf16). A cache that cannot hold one `--max-model-len` sequence is refused at load with the GiB per 1000 tokens it needs. |
| `--gpu-priority <P>` | `low`, `medium` (`default`), `high` | `low` | Queue priority against other programs (`VK_KHR/EXT_global_priority`). `low` lets the desktop go first. `high` needs privileges; when the driver refuses, the device is opened without a priority. |
| `--gpu-timeout <S>` | `u64` seconds | `60` | How long one GPU submission may take before the GPU counts as hung. Then the engine fails all requests and the process exits with code `70`. Must be at least 1. |

### Chat behaviour

| Flag | Values | Effect |
|---|---|---|
| `--enable-auto-tool-choice` | flag | Parse tool calls in the output into `tool_calls`. Needs `--tool-call-parser`. |
| `--tool-call-parser <P>` | `hermes`, `qwen3_coder`, `qwen3_xml`, `qwen` | All four select the one parser, which reads both forms inside `<tool_call>` blocks: hermes JSON (`{"name": ..., "arguments": {...}}`) and Qwen3-Coder XML (`<function=f><parameter=k>v</parameter></function>`, values typed by the tool's schema). Others: `--tool-call-parser <p> is not supported (hermes, qwen3_coder and qwen3_xml are)`. |
| `--reasoning-parser <P>` | `qwen3`, `deepseek_r1` | Text inside `<think>...</think>` goes to `reasoning_content`. With `deepseek_r1` the output is taken to start inside the reasoning block; with `qwen3` too when the rendered prompt opened the block (Qwen3.5 and later with `enable_thinking: true`), so only `</think>` appears in the output. |
| `--reasoning-budget <N>` | `-1` (no limit, default), `0`, a token count | llama-server's flag: after N tokens inside a `<think>` block, `</think>` is written for the model (one forced token per step) and the answer follows; `0` closes the block at once. Chat requests only; ignored with a note when the tokenizer has no `</think>` token. A block the model closes itself is left alone. |
| `--reasoning-budget-message <TEXT>` | text | Written (on its own line) before the forced `</think>`, as llama-server's flag; default nothing. |
| `--generation-config <G>` | `auto` (default) or anything else (`vllm`) | `auto` reads the model's `generation_config.json` for sampling defaults (temperature, top-p, top-k, min-p, repetition penalty, extra end tokens) and prints them; any other value ignores the file. |
| `--speculative-config <JSON>` | vLLM's JSON: `{"method": "ngram", "num_speculative_tokens": N, "prompt_lookup_max": M, "prompt_lookup_min": m}` or `{"method": "mtp", "num_speculative_tokens": N, "draft_p_min": p, "num_lookup_tokens": L}`, and `max_draft_seqs` | Speculative decoding: drafts are checked in the same pass, accepted ones save a pass each, and the output is what plain decoding samples. **`ngram`** (prompt lookup): each decoding sequence gets up to N tokens copied from what followed the latest earlier occurrence of its last m..M tokens; defaults N 4 (1-16), lookup 2..4 (a missing bound follows the other). Helps output that repeats the prompt (code edits: 2.5x on the 27B), costs a little on new text. **`mtp`** (also `qwen3_5_mtp`, `qwen3_next_mtp`): the model's multi-token-prediction head (Qwen3.5/3.8 checkpoints that carry one, GGUF `nextn` blocks included) drafts up to N tokens (default 3, 1-16) after every pass, stopping at a pick less likely than p (default 0.5; 0 keeps all); prompt lookup comes first, matching m..M tokens (default 5..10) and drafting up to L (default 6; 0: head only). Loads the head (one more attention layer and its KV cache, about 0.2 GiB of weights on the 27B); refused when the model has none. On the 27B: 1.6x on new text, 3.1x on code edits. Both: `max_draft_seqs` 1 on models with DeltaNet layers (each drafting sequence keeps a state snapshot per draft row, about 0.14 GiB each on the 27B) and 4 otherwise. `ngram` is ignored with a note on the CPU; other methods are refused. See [Performance](../../guides/performance.md). |
| `--limit-mm-per-prompt <L>` | `{"image": N}` or `image=N` | Images per request. `0` (or a limit that names no `image`) does not load the vision encoder. Not given: no limit, and the encoder is loaded when the checkpoint has one. |
| `--enable-prefix-caching` | flag | Accepted; prefix caching is on by default. |
| `--no-enable-prefix-caching` | flag | Turns the prefix cache off. |

### Accepted for compatibility

| Flag | Behaviour |
|---|---|
| `--dtype <D>` | `auto`, `bfloat16`, `bf16` are silent; any other value prints `bellows: --dtype <d> ignored: weights stay bf16, compute is f32`. Weights are kept in the format the checkpoint stores (bf16, FP8, int4, GGUF blocks); the flag never converts them. |
| `--quantization <Q>` | `fp8`, `compressed-tensors`, `awq`, `awq_marlin` are accepted (the checkpoint's tensors decide the format); any other value fails: `--quantization <q> is not supported (bf16, float8, compressed-tensors int4 and AWQ checkpoints load as they are)`. |
| `--tensor-parallel-size <N>` | Must be `1` (default): `bellows runs on one GPU: --tensor-parallel-size must be 1`. |
| `--trust-remote-code` | Ignored: no remote code is ever run. |
| `--disable-log-requests`, `--enforce-eager`, `--swap-space <S>` | Parsed and ignored. |

### Shutdown and failure

`SIGTERM` (Kubernetes, Switchboard's stop) or `SIGINT` stops accepting connections and returns; the process prints `bellows: stopped` and exits `0`. A GPU hang or device loss exits `70` (see [exit codes](index.md#exit-codes)).

### Example

```bash
bellows serve Qwen/Qwen3-0.6B --port 8001 --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
```

## bellows generate

```text
bellows generate [OPTIONS] <MODEL> <PROMPT>
```

Runs one prompt through the engine and streams the text to standard output, then prints timing on standard error.

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `<MODEL>` | path or Hub id | - | The model. |
| `<PROMPT>` | string | - | The prompt. |
| `--chat` | flag | off | Wrap the prompt as one user message in the model's chat template (with the generation prompt). Fails with `this model has no chat template` when there is none. |
| `--max-tokens <N>` | `usize` | `256` | Tokens to generate at most. |
| `--temperature <F>` | `f32` | `generation_config.json`, else greedy defaults | Sampling temperature (`0` is greedy). |
| `--top-p <F>`, `--top-k <N>` | | from `generation_config.json` | Nucleus and top-k filtering. |
| `--seed <N>` | `u64` | none | Seed for sampling. |
| `--max-model-len <N>` | `u32` | `4096` | KV capacity of the one sequence. |
| `--kv-cache-dtype <T>` | string | `auto` | As for `serve`. |
| `--device <D>` | index or name | default GPU | As for `serve`. |

Without `--chat` the prompt is printed first and encoded with the tokenizer's special tokens (BOS where the model adds one); with `--chat` the rendered template is encoded as is. The model is loaded with room for one sequence (`max_seqs = 1`) at the default device priority and timeout. The run ends at an end token or `--max-tokens`.

```text
$ bellows generate Qwen3.5-9B-IQ4_XS-4.20bpw.gguf "$(cat prompt.txt)" --max-tokens 48 --temperature 0
bellows: loaded ... (32 layers) on AMD Radeon RX 7900 XTX (RADV NAVI31) in 9.5s: ...
Golden leaves drift down,
Cool rain washes dust away,
Silence fills the air.
prompt 19 tokens in 50 ms; 22 tokens at 98.3 tok/s
```

## bellows embed

```text
bellows embed [OPTIONS] <MODEL> [TEXTS]...
```

Embeds each text with the decoder (last-token pooling), L2-normalises the vector, and prints one JSON object per line, in the order given: `{"text":"<text>","embedding":[...]}` with six decimals per number. The elapsed time is printed on standard error.

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `<MODEL>` | path or Hub id | - | An embedding model (e.g. Qwen3-Embedding). |
| `[TEXTS]...` | strings | none | The texts. |
| `--prefix <P>` | string | empty | Prepended to every text (e.g. the Qwen3-Embedding query instruction). |
| `--max-model-len <N>` | `u32` | `2048` | Longest text in tokens; also the tokens per step. |
| `--device <D>` | index or name | default GPU | As for `serve`. |

The texts are encoded with the tokenizer's special tokens. Up to 64 run in one batch.

```bash
bellows embed Qwen/Qwen3-Embedding-0.6B "first text" "second text" > vectors.jsonl
```

## bellows bench

```text
bellows bench [OPTIONS] <MODEL>
```

Measures throughput with random prompts (token ids drawn from the first 100 000 of the vocabulary, fixed seeds) and greedy decoding that ignores end tokens. A warm-up request runs first (the driver compiles pipelines on first use). For each batch size `n`:

1. **prefill**: `n` requests of `--prompt-len` tokens generating one token; tokens per second over the run;
2. **decode**: `n` requests of `--context` tokens generating `--gen` tokens each; the time of the same requests generating one token is measured separately and subtracted, so the number is decode only.

The table is printed on standard output in Markdown:

```text
| batch | prefill tok/s (512-token prompts) | decode tok/s (32 tokens after 16) | per request |
| ---: | ---: | ---: | ---: |
| 1 | 2571 | 98 | 98.3 |
| 8 | 3268 | 291 | 36.4 |
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `<MODEL>` | path or Hub id | - | The model. |
| `--prompt-len <N>` | `usize` | `512` | Prompt tokens per request in the prefill measurement. |
| `--gen <N>` | `usize` | `128` | Tokens generated per request in the decode measurement. |
| `--context <N>` | `usize` | `16` | Prompt tokens per request in the decode measurement. |
| `--batch <LIST>` | comma-separated | `1,8,32` | Batch sizes to measure. The model is loaded with room for the largest (`max_seqs`). |
| `--max-batch-tokens <N>` | `u32` | `2048` | Tokens per forward pass. |
| `--max-model-len <N>` | `u32` | `4096` | Sequence capacity. |
| `--gpu-memory-utilization <F>` | `f32` | `0.8` | As for `serve`. |
| `--kv-cache-dtype <T>` | string | `auto` | As for `serve`. |
| `--profile` | flag | off | After each decode row, print on standard error the wall time, the GPU busy time, and the 12 kernels with the most GPU time (total ms, share, calls, µs per call). |
| `--device <D>` | index or name | default GPU | As for `serve`. |

```text
  decode, batch 1: wall 0.32s, GPU busy 0.32s (100%)
    matvec_gguf23x1       109.2 ms  27.8%     2295 calls     47.6 us/call
    ...
```

A GPU hang during `bench` is an error (exit `1`), not exit `70`: the one-shot commands do not install the fatal hook.
