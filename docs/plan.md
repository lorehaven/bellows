# Bellows: plan

Bellows is a small LLM inference engine and OpenAI-compatible server, written in Rust and running on
the GPU through **Vulkan compute**. It replaces ROCm + vLLM in the homecloud estate: one static
binary, the open RADV driver, no Python, no per-architecture GPU builds. Forge depends on it
(Switchboard launches it, Sage talks to it, and its API types are a crate forge can use).

## Goals

* **Keep what forge uses from vLLM.** Measured from the forge sources (2026-12-04):
  * `POST /v1/chat/completions`: `stream` (SSE), `stop`, `seed`, `n`, `max_tokens`, sampling
    (`temperature`, `top_p`, `top_k`), `tools` with auto tool choice (hermes parser),
    `response_format: json_schema` (guided decoding), `chat_template_kwargs.enable_thinking`,
    `image_url` content parts.
  * `POST /v1/embeddings` (Qwen3-Embedding-0.6B, last-token pooling).
  * `POST /rerank` (BAAI/bge-reranker-v2-m3, an XLM-RoBERTa cross-encoder).
  * `GET /v1/models`, `GET /health`, Prometheus `GET /metrics`.
  * The launch flags Switchboard passes to `vllm serve`: `--port --host --max-model-len
    --gpu-memory-utilization --max-num-seqs --dtype --quantization --enable-prefix-caching
    --enable-auto-tool-choice --tool-call-parser --limit-mm-per-prompt --runner --convert --task`.
    Bellows accepts the same flags, so Switchboard only swaps the image and the command.
* **Throughput, not only latency.** Continuous batching, paged KV cache, prefix caching and chunked
  prefill are what make vLLM worth its weight; they are in scope.
* **Minimal dependencies.** No third-party crates. Our own stack where something is needed:
  `quench-serde` (JSON), `quench-args` (CLI), `quench-http` + `tokio` (the server only).
  Vulkan is reached through a hand-written FFI layer, not `ash`/`wgpu`.
* **Same binary on both machines.** lorien (7900 XTX, gfx1100, 24 GB) and ossiriand (gfx1201,
  32 GiB). Device-specific tuning is chosen at run time from device properties.

## Non-goals (for now)

* Talking to the kernel driver directly (tinygrad-style). Vulkan + RADV is the floor.
* NVIDIA/Intel tuning. They may work through Vulkan, they are not tested.
* Training, LoRA serving, pipeline/tensor parallelism across GPUs.
* Every model on the Hub. Architectures are added when the estate needs them.

## Architecture

```
bellows            CLI: serve | embed | generate | bench | devices      (quench-args)
bellows-server     OpenAI API, SSE, metrics, chat templates, tool/reasoning parsers (quench-http)
bellows-engine     scheduler (continuous batching), paged KV blocks, prefix cache, sampler,
                   guided decoding, request lifecycle
bellows-model      safetensors/config loading, weights on the GPU, architectures
                   (qwen3, llama/mistral, qwen3.5 hybrid, xlm-roberta, ...), CPU reference forward
bellows-tokenizer  tokenizer.json: byte-level BPE, Unigram (SentencePiece), added/special tokens
bellows-kernels    GLSL compute shaders, checked-in SPIR-V, typed launch functions
bellows-core       dtypes (bf16/f16/fp8), CPU reference ops
bellows-vk         Vulkan: hand-written FFI, loader, device, buffers, pipelines, command recording
```

### Where `unsafe` is allowed

Calling Vulkan is FFI, so it cannot be done without `unsafe`. All of it lives in `bellows-vk`:
the library is opened with `dlopen`, every entry point is loaded once, and the crate exposes a
safe API (owned handles freed on drop, buffers checked against their sizes, push constants as
plain bytes). Every other crate has `unsafe_code = "forbid"`. Each `unsafe` block carries a
`SAFETY:` note, and `bellows-vk` has tests that run on a real device. This is the same
"confined, tested, documented exception" rule as `quench_core::env`.

One more exception, decided 2026-12-04 for `--device cpu`: `bellows-core` makes one `unsafe`
call, entering its AVX-512 BF16 matrix kernels (`#[target_feature]` code, about 1.7x the f32
rate) after a run-time CPU check; the crate denies `unsafe_code` and allows it on that one
function (`cpu_bf16::call`), whose soundness argument is written beside it.

### Shaders

GLSL 4.50 compute shaders in `crates/bellows-kernels/glsl`, compiled with `glslc` by
`scripts/shaders.sh` into `crates/bellows-kernels/spv`, which is checked in. Building bellows
(and forge, which depends on it) needs no shader compiler; a test fails when a `.spv` is older
than its source. Every kernel has a test against the CPU reference in `bellows-core`.

### Memory

`--gpu-memory-utilization` keeps its vLLM meaning: weights + activations + KV blocks may use that
share of the device's heap. Unlike vLLM there is no ~3 GiB launch reserve (no PyTorch caching
allocator, no CUDA graphs capture), so Switchboard's fit check becomes honest.

### Resource guards (shared GPU: lorien's desktop, other models)

* **Other processes' memory counts.** With `VK_EXT_memory_budget` (RADV has it) bellows reads
  what the driver says is free now, other processes' VRAM already subtracted. Weights are
  refused before loading when the checkpoint does not fit. The KV cache is sized to the
  smaller of `--gpu-memory-utilization` of the heap and what is free less
  `--gpu-memory-reserve` (default 1 GiB). Errors name the GiB other processes hold. All memory is
  taken at startup; requests never allocate.
* **Low GPU priority** (`--gpu-priority low|medium|high`, default low) through
  `VK_KHR_global_priority`: the desktop's work goes first when both want the GPU. On lorien it
  costs nothing when the GPU is otherwise idle (Qwen3.5-0.8B decode 276 tok/s at low).
* **Hang watchdog:** a submission that takes longer than `--gpu-timeout` (default 60 s), or a
  lost device, marks the context lost. The engine fails every request, `/health` turns 503 and
  the process exits with code 70 so Kubernetes restarts it.
* **Request cap:** `--max-pending-requests` (default 1024; 0 = none) bounds queued plus running
  requests. Requests over the cap get 503 (`ServiceUnavailableError`), checked per HTTP request
  before anything is queued.
* bellows never stops or kills other processes. Making room on a shared GPU is Switchboard's or
  Gantry's job.

## What is hard, and the plan for each

| Area | Approach |
| --- | --- |
| Decode speed (memory bound) | Matrix-vector kernels that read each weight once per step for the whole batch; aim for 70-80% of memory bandwidth. Command buffers recorded once per batch shape and replayed (the vLLM "CUDA graphs" equivalent). |
| Prefill speed (compute bound) | `VK_KHR_cooperative_matrix` (WMMA on RDNA3/4) for GEMM, with a portable tiled fallback. |
| Attention | Paged flash-attention kernels (prefill and decode variants) reading KV blocks through a block table. |
| Quantized weights | FP8 (W8A16, what `Qwen3.5-9B-FP8-dynamic` uses), int4 AWQ / compressed-tensors (Bielik), dequantized inside the GEMM/GEMV. KV cache in fp16, then fp8. |
| Guided decoding | JSON schema → grammar → per-step token mask, using a precomputed vocabulary trie. |
| Chat templates | A small Jinja subset interpreter (what the Qwen, Llama, Mistral and Bielik templates use), tested against the reference outputs of each template. |
| Correctness | Each architecture is checked layer by layer against the CPU reference, and end to end against vLLM outputs captured from the cluster (embeddings, greedy completions). |

## Milestones

| # | Milestone | Done when |
| --- | --- | --- |
| **M0** | **Foundation (this draft).** Vulkan layer, kernels, safetensors, BPE tokenizer, Qwen3 forward on GPU with a contiguous KV cache, CPU reference, CLI `devices` / `embed` / `generate`. | Qwen3-Embedding-0.6B embeddings from the GPU match the CPU reference and vLLM on the cluster. |
| M1 | **Serving core.** Paged KV, block manager, continuous-batching scheduler, chunked prefill, sampling params, stop strings, streaming; server with chat/completions/embeddings/models/health/metrics; Jinja-subset chat templates; vLLM-compatible flags. | Sage runs against bellows on lorien with Qwen3 (dense) for chat and embeddings. |
| M2 | **Performance.** Cooperative-matrix GEMM, batched GEMV, paged flash attention, recorded command buffers, fused norm/rope/act kernels, `bellows bench`. | Within 70% of vLLM tokens/s on ossiriand for the same model and concurrency. |
| M3 | **Quantization.** FP8 W8A16, int4 AWQ/compressed-tensors, fp8 KV cache, YaRN rope scaling. | Qwen3.5-9B-FP8 and Bielik-11B-AWQ load and match vLLM greedy output. |
| M4 | **vLLM features.** Prefix caching, guided decoding (`json_schema`), hermes tool-call parser, Qwen reasoning parser, `n > 1`, `seed`, logprobs. | Sage's grounded pipeline and tool calls pass its eval set on bellows. |
| M5 | **Architectures.** Llama/Mistral (Bielik), XLM-RoBERTa + `/rerank`, Qwen3.5 hybrid (gated DeltaNet linear attention), Qwen3-MoE, vision encoder for `image_url`. | Every model in `SAGE_DEFAULT_MODELS` runs on bellows. |
| M6 | **Estate integration.** Container image (binary + Mesa RADV), homecloud overlay, Switchboard "engine = bellows", crates on the Warehouse registry, forge depends on `bellows-api`. | vLLM image removed from ossiriand. |

## M0 results (2026-12-04, lorien, 7900 XTX, RADV)

* Vulkan layer, 6 kernels (embed, rmsnorm, bf16 matmul, rope, attention, silu*mul), each equal to
  the CPU reference within 1e-3 (matmul) to 1e-6.
* Tokenizer: identical ids to HF `tokenizers` on 11 cases (emoji, Polish, CJK, specials, CRLF).
* Qwen3-Embedding-0.6B: GPU vs CPU reference hidden-state cosine > 0.9999, same argmax; chunked
  prefill and prefill+decode agree. **Against vLLM on ossiriand: cosine 0.99995** on 3 texts,
  same token counts (49 = 49).
* Speed with the draft kernels: 0.4 s load, ~10 ms for a 10-28 token prompt, ~227 tok/s decode
  for the 0.6B model (one sequence, logits copied to the CPU each step). M2 is where speed is
  worked on; these numbers are the baseline.

### Known M0 limits

* One sequence, contiguous f32 KV cache, attention holds all scores in shared memory
  (max ~16k keys on RDNA3). Each tensor is its own allocation (no sub-allocator yet).
* bf16/f16/f32 weights only; `attention_bias`/`mlp_bias` and `rope_scaling` are refused.
* Tokenizer: byte-level BPE with the Qwen / Llama 3 split only; no NFC normalisation.
* Synchronous submits: the CPU waits for every command buffer.

## M1 results (2026-12-04, lorien, 7900 XTX)

Done:

* Paged f16 KV cache sized from `--gpu-memory-utilization`. Paged attention uses an online
  softmax over 1024-key tiles, so context length is unbounded.
* Continuous-batching scheduler (`bellows-engine`): waiting/running queues, chunked prefill mixed
  with decode under `max_num_batched_tokens`/`max_num_seqs`, and preemption by recompute. Tested
  with a KV-simulating fake model: block pressure, preemption, aborts and stop tokens.
* `bellows-chat`:
  * HF chat templates on `quench-template`. This needed new quench-template features
    (`trim_blocks`, `lstrip_blocks`, `namespace()`, `set ns.attr`, type tests that are false on
    undefined values), plus a Python-style `tojson`. The Qwen3 template renders **byte-identical
    to Jinja2** on 6 cases (tools, tool responses, thinking on/off).
  * Incremental detokenisation, stop strings, hermes tool calls, and `<think>` reasoning (qwen3
    and deepseek_r1 styles).
* `bellows-server` (quench-http + tokio): the routes below. Each has an end-to-end test over a
  real socket with a scripted model.
  * `/v1/chat/completions` (SSE, `n`, tools, `reasoning_content`, `stream_options.include_usage`,
    `chat_template_kwargs`)
  * `/v1/completions`
  * `/v1/embeddings` (float/base64, `dimensions`)
  * `/v1/models`, `/health`, `/version`, `/tokenize`, `/detokenize`
  * `/metrics`, with vLLM metric names
  * Sampling defaults come from `generation_config.json`, as in vLLM.
* `bellows serve` takes the flags forge passes to vLLM: `--runner pooling --convert embed`,
  `--task`, `--enable-auto-tool-choice --tool-call-parser hermes`, `--reasoning-parser`,
  `--max-model-len`, `--max-num-seqs`, `--gpu-memory-utilization`, `--dtype`, `--device`,
  `--limit-mm-per-prompt` and others. `--quantization` and `--tensor-parallel-size` > 1 are
  refused.

Measured with the real server and Qwen3-1.7B:

* Chat with thinking, tool calls (`get_weather` → `{"city": "Gdańsk"}`), streaming and usage all
  work. A client disconnect aborts the request.
* Throughput, 256 tokens per request: about 100 tok/s for 1 request, 323 tok/s aggregate for 8,
  and 512 tok/s for 32. Kernels are still the M0 drafts.
* Served Qwen3-Embedding-0.6B: cosine **0.99994-0.99995** against vLLM, with identical token
  counts.

## M2 results (2026-12-04, lorien, 7900 XTX, RADV, Qwen3-1.7B bf16)

`bellows bench Qwen/Qwen3-1.7B --batch 1,8,32,64 --gen 64` (prefill: 512-token prompts; decode:
64 tokens after a 16-token prompt, its prefill subtracted):

| batch | prefill tok/s M1 → M2 | decode tok/s M1 → M2 |
| ---: | ---: | ---: |
| 1 | 1094 → 11916 | 106 → 178 |
| 8 | 1092 → 16902 | 320 → 992 |
| 32 | 1094 → 17110 | 548 → 2195 |
| 64 | - → 17072 | - → 3538 |

2048-token prompts prefill at about 14k tok/s; decode after 2048 tokens of context: 155 tok/s
(batch 1), 620 tok/s (batch 8, where reading the KV cache is ~45% of the step).

What changed:

* **Device features.** `vkGetPhysicalDeviceFeatures2` reads f16, int8, 8/16-bit storage and
  `VK_KHR_cooperative_matrix`; they are enabled at device creation. The f16 matrix shapes
  (`[16, 16, 16]` on RDNA3) and the subgroup size come from the driver. `bellows devices` prints them.
* **matvec_bf16** for up to 8 rows: 16-byte weight loads, 4 in flight per thread, subgroup
  reduction, a pipeline per row count (1, 2, 4, 8) through a specialization constant. Streams
  the weights at 730-915 GB/s with a cold cache (960 GB/s peak).
* **matmul_coop**: cooperative-matrix GEMM, f16 tiles in shared memory, f32 accumulation,
  register prefetch of the next K slice. Three builds chosen by M: a 16-row strip (M <= 16), a
  64-row stack (M <= 64) and 128x128 blocks for prefill (40-66 TFLOP/s).
* **Attention.** Decode: workgroups per (row, KV head, up to 8 query heads), coalesced K/V rows,
  subgroup dot products, keys split across workgroups for long contexts with a combine kernel
  (flash decoding). Prefill: `flash_attention` takes 64 consecutive rows of a sequence per
  workgroup and runs QK^T and PV on cooperative matrices with an online softmax (6x faster than
  the per-row kernel at 2048 tokens). `attention_plan` sends runs of 16+ rows to it.
* **Fusion.** q/k/v are one stacked weight and one matmul; per-head q/k norm, RoPE and the f16
  KV-cache store are one kernel (`qkv_rope_store`). 9-10 dispatches per layer instead of 16.
* **No per-forward staging.** Inputs were already host-visible; outputs are now copied into
  persistent readback buffers in the forward's own command buffer and read as f32 directly.
* `bellows bench --profile` prints GPU time per kernel (timestamp queries); `--context` sets the
  decode prompt length. `examples/matmul_bench.rs` times the matmul builds on model shapes with
  the weights rotated past the 96 MiB last-level cache.

Not measured: the "70% of vLLM" exit criterion. vLLM on lorien does not start (its ROCm
`libamd_smi` lacks `amdsmi_set_gpu_clk_range`), so the comparison waits for a run on ossiriand.

Left for later in M2's area: GPU-side sampling (the logits copy and the CPU argmax are most of
the remaining host time at batch 32+), folding rmsnorm and silu*mul into the matmuls, and
recorded command buffers (GPU busy is already 93% at batch 1).

## M3 progress

* **FP8 weights** (W8A16): float8 e4m3 checkpoints with per-tensor, per-channel or 128x128
  block scales (`*_scale` / `*_weight_scale_inv`), as compressed-tensors `float-quantized` and
  `quant_method: fp8` write them. The matvec and GEMM kernels decode e4m3 in registers (the 7
  magnitude bits moved to f16 bits 13..7, times 2^8). Qwen3-1.7B-FP8-dynamic: decode 242 / 1071
  / 2228 / 3627 tok/s at batch 1 / 8 / 32 / 64 against 178 / 992 / 2195 / 3538 for bf16.
* **RoPE scaling**: linear, YaRN and llama3, as HF's `modeling_rope_utils` (tested against its
  frequencies).
* **fp8 KV cache** (`--kv-cache-dtype fp8`): e4m3 with scale 1, four values per word, written by
  `qkv_rope_store` (round to nearest even, saturating at +-448) and read by both attention
  kernels. Twice the KV blocks. On Qwen3-1.7B after 2048 tokens: decode 153 / 545 / 810 tok/s
  (batch 1 / 8 / 32) against 174 / 670 / 1052 with f16; the e4m3 decode costs ALU in a kernel
  that is latency-bound. Decode attention now takes two keys per step, and with rows narrower
  than a subgroup (fp8, small heads) two or four keys per subgroup (specialization constant).
  Trap: a runtime stride into the shared merge array made the kernel 2.4x slower on RADV.
* **int4 weights** (W4A16): compressed-tensors `pack-quantized` (symmetric or with zero
  points, groups along k; not activation-ordered `g_idx`) and AWQ GEMM checkpoints, repacked at
  load to one layout: eight nibbles per word along k, a `packHalf2x16(scale, zero)` per row and
  group. Same matvec/GEMM bodies (`W_INT4`). Decode at batch 1 / 8 / 32, prompt 16:
  Qwen3-1.7B w4a16 299 / 1220 / 2376 tok/s (bf16 181 / 1020 / 2245, FP8 243 / 1070 / 2230);
  Qwen3-4B-AWQ 179 / 653 / 1334. GPTQ (`quant_method: gptq`) is not read yet.

Not checked: M3's exit criterion. Qwen3.5-9B-FP8 is a hybrid (gated DeltaNet) model, which
comes with M5, and the greedy comparison with vLLM needs ossiriand.

## M4 progress

* **Prefix caching** (on by default, `--no-enable-prefix-caching` turns it off): full KV
  blocks are registered under a 128-bit hash of their whole prefix. Freed cached blocks wait in
  an LRU list and are only reused when no plain free block is left. A new request takes the
  cached blocks matching its prompt (all but the last token). `vllm:prefix_cache_queries_total`
  / `_hits_total` on `/metrics`. Qwen3-1.7B, 8k-token prompt asked twice: 1027 ms, then 177 ms,
  same greedy output.
* **Logprobs**: chat `logprobs` + `top_logprobs` (up to 20) and completions `logprobs: n`, in
  OpenAI's shapes, streamed too. Raw logprobs (before temperature and penalties), as vLLM V1.
* **Structured output** (`bellows-guide`): `response_format` `json_schema` / `json_object`,
  vLLM's `guided_json` / `guided_choice` and `structured_outputs.{json,choice}`. A JSON schema
  becomes a byte-level pushdown matcher (a set of stacks, for `anyOf`). The sampler samples,
  checks the token against the matcher and resamples without it on a miss (after 16 misses
  the whole vocabulary is checked once). Strict like xgrammar: schema property order, no extra
  keys. With a reasoning parser the constraint starts after `</think>`. Regex and grammar
  guides are refused. About 7% slower decode than unconstrained on Qwen3-1.7B.
* **Tool choice**: a named function (the output is its arguments; finish `stop`, as vLLM) and
  `required` (a list of `{name, parameters}`; finish `tool_calls`), streamed as one
  `tool_calls` delta.
* `continue_final_message` (the render is cut after the last message, as HF does) and
  completions `echo`.

Not checked: M4's exit criterion (Sage's eval set on bellows). That runs Sage from forge, so it
waits for M6.

## M5 progress

* **Biases** on any linear layer (Llama `attention_bias`/`mlp_bias`, Qwen2 q/k/v): added in the
  matmul store (a stride-0 cooperative-matrix load of the bias in the GEMM). Bielik-4.5B-v3.0
  and Qwen2.5-0.5B match the CPU reference; Bielik decodes at 72 tok/s, prefills at 4.8k tok/s
  (bf16, lorien). Mistral itself untested (gated download).
* **SentencePiece tokenizers**: BPE with `▁` and byte fallback, as the legacy normaliser
  (Llama 2, Bielik) or a `Metaspace` pre-tokenizer; Unigram (XLM-RoBERTa) with SentencePiece's
  precompiled `nmt_nfkc` map (a Darts trie read from `tokenizer.json`), `Strip`, `Replace`;
  pair templates. Matches HF `tokenizers` on Bielik and bge-reranker test texts (Polish, CJK,
  Arabic, Devanagari, emoji, full-width, ligatures, CRLF). Graphemes are approximated without
  Unicode tables (see `spm.rs`).
* **Cross-encoders** (`XLMRobertaForSequenceClassification`, bge-reranker-v2-m3): post-LN
  encoder with layer norm, GELU, absolute positions; attention through the paged cache with an
  identity rotary table and a non-causal build of the flash kernel. The engine gives a model
  that is not causal whole prompts only and no prefix cache. `/rerank` (`/v1`, `/v2`) and
  `/score`, vLLM's shapes, sigmoid of the logit. `--runner pooling --convert classify` (what
  Switchboard passes) or auto-detected. Logits match the f32 reference within 0.012 and the
  model card's examples within 0.012. 32 documents of 348 tokens in 186 ms (60k tok/s).
* **Qwen3.5 hybrid** (text only; images refused with a 400): 3 gated `DeltaNet` layers per
  attention layer. Attention layers have an output gate (q_proj rows reordered at load into
  `[q | k | v | gate]`, a `gate_mul` kernel) and partial rotary (first 64 of 256 dims, the
  strided `qkv_rope_store_with`). Norms are `1 + w`, applied as a weight offset in f32 (folding
  into bf16 would round). `DeltaNet` layers: one fused `[qkv | z | b | a]` projection, a causal
  conv kernel continuing from a per-sequence conv state, a state-update kernel, and a gated
  delta-rule kernel (one workgroup per value head and sequence, the state column in registers,
  token by token, gated RMS norm fused). Per-sequence state lives in `max_seqs` slots
  (`Batch::states`); the engine hands out a slot on admission, frees it on finish/preemption,
  and turns the prefix cache off for recurrent models. Checks: the CPU reference matches HF
  transformers (f32) on Qwen3.5-0.8B; the GPU path matches the reference within 5e-4 relative,
  in one pass and in chunks; greedy chat output equals HF's. The 0.8B decodes at ~265 tok/s
  and prefills 2k tokens in 0.15 s on lorien. The tokenizer's new split pattern (letters and
  marks, `\p{M}`) uses generated Unicode 16 tables (`scripts/unicode_tables.py`). Not done: the
  NFC normaliser (only text that is not NFC differs), a chunked (parallel) delta-rule form for
  long prefills.
* **Qwen3-MoE** (`num_experts`, `decoder_sparse_step`, `mlp_only_layers`): the router
  matmul, a routing kernel (softmax, top-k with torch's tie order, optional renormalisation)
  that appends each (row, expert) pair to its expert's list on the GPU, a grouped matvec over
  the stacked experts' weights (any weight format; 1 or 8 pairs per workgroup), and a weighted
  combine into the residual. No host round trip inside the forward. Checked on
  yujiepan/qwen3-moe-tiny-random (one dense and one sparse layer): the CPU reference matches HF
  transformers within 1e-3, the GPU path the reference within 7e-4 (prefill and decode).
* **Vision encoder** (Qwen3.5's ViT, `image_url` parts): the server decodes `data:` URLs
  (quench-image: PNG, JPEG, GIF, WebP; http(s) URLs are refused, Sage only sends data URLs),
  preprocesses as HF's `Qwen2VLImageProcessorFast` (white background, `smart_resize`, PIL's
  antialiased bicubic, patches in merge order) and expands each `<|image_pad|>` the template
  leaves to the image's token count, so usage and length checks are exact. On admission the
  engine runs the tower (`Model::prepare_images`): patch embed + interpolated learned
  positions, 2D rotary through `qkv_rope_store` with a per-patch table, bidirectional flash
  attention over a scratch paged cache, GELU-tanh MLPs, the 2x2 merger. Batches carry the
  image embeddings for their rows (`Batch::embeds`, copied over the token embeddings) and
  interleaved M-RoPE (t, h, w) positions (`Batch::rope3`, a per-row rotary table); text after
  an image continues at `index + delta`. Sequences with images skip the prefix cache.
  `--limit-mm-per-prompt` (`{"image": N}` or `image=N`): 0 does not load the tower, N caps
  images per request. Checks on Qwen3.5-0.8B: preprocessing equals HF's pixel values; the CPU
  tower matches HF within 1% of the mean magnitude; the GPU tower the CPU one at cosine
  0.99998; the image prompt's logits match HF (CPU) and the GPU path the CPU (chunked inside
  the image); a served request gives HF's greedy output token for token. Known difference:
  quench-image's JPEG decoder takes chroma from the nearest sample (libjpeg interpolates), so
  JPEG pixels differ by up to 72 levels at colour edges (mean 0.6); resizing itself matches HF
  within one 8-bit step. Fix belongs in quench-image (fancy upsampling). Not done: videos,
  deepstack features (Qwen3-VL), http image URLs.

### 30B-A3B MoE check (2026-12-04)

RedHatAI/Qwen3-30B-A3B-quantized.w4a16 (int4 compressed-tensors, 48 layers, 128 experts, top 8)
loads in 7.8 s, 20.17 GiB on lorien. Greedy output equals HF transformers (weights dequantized to
bf16 independently, CPU) for 40 tokens of a chat prompt. Speed: decode 70 tok/s (batch 1), 190
(batch 8); prefill 1136 / 1421 tok/s, much slower than dense models. Done 2026-12-05: the MoE
GEMM (`moe_coop_*`) prefills 3228 / 6524 tok/s and decodes 311 tok/s at batch 32 (219). Also: a MoE layer whose expert tensors differ in type (GGUF) is now refused at load
instead of being read as one weight.

### GGUF (2026-12-04)

Added before the first release so artificer keeps its GGUF models on bellows (the user's call).
`bellows serve|generate|bench <file>.gguf` (split `-NNNNN-of-NNNNN.gguf` files too): the reader
(`bellows-model::gguf`) maps qwen35 / qwen3 / qwen3moe / qwen2 / llama tensors to the HF names
and synthesizes `config.json` (`gguf_model::config_json`); the tokenizer (`Tokenizer::from_gguf`,
BPE with the `tokenizer.ggml.pre` split pattern) and chat template come from the metadata.
Weights stay in their GGUF blocks on the device (padded to 4-byte slots); the matvec, coop
GEMM and MoE kernels decode F32/F16/BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K,
IQ4_NL, IQ4_XS, IQ3_XXS and IQ2_XXS (`weights.glsl`, `W_GGUF`, one build per type via a
specialization constant; the i-quant tables are a storage buffer). A fused weight whose parts
are different types (GGUF picks a type per tensor) is several matmuls writing column ranges
(`Kernels::matmul_strided`). llama.cpp's conversions undone at load: norms stored as `1 + w`
(qwen35), `A_log` stored as `-exp(A_log)`, rotary-permuted llama q/k rows; the value heads it
reorders to tiled order are read in that order (`DeltaShape::tiled`). The trailing MTP blocks
(`nextn_predict_layers`) are skipped. Not loaded from GGUF: vision towers, `rope_freqs`
(Llama 3.1 scaling), other architectures (e.g. qwen3next, the dflash draft model).

Checks: every block type decodes as gguf-py (CPU) and the GPU kernels match the CPU
dequantization for batch 1..2048; greedy output equals llama.cpp's (`llama-server`, reference
only) token for token on artificer's Qwen3.5-9B IQ4_XS and Qwen3.8-27B IQ3_S. Speed on
lorien (batch 1 decode): 9B 107 tok/s (llama.cpp 109), 27B 39 tok/s (llama.cpp 45); the 27B's
IQ3_XXS matvec streams ~515 GB/s, rmsnorm/gated_delta launch overhead is the rest. The token
embedding is dequantized to bf16 (2.5 GB on the 27B; a GGUF embedding lookup is a later
saving).

Found on the way: (1) a forward pass was one submission; a 27B 2048-row prefill (~2.3 s)
tripped amdgpu's ring timeout (ring reset, our context only). Passes now resubmit every
`SUBMIT_ROWS / rows` layers (`Recorder::resubmit`). (2) The linear-attention state is
`max_seqs × layers × heads × 128 × 128` f32: 9.4 GiB for 64 sequences of the 27B. Load
refuses up front with the `--max-num-seqs` that fits; `generate` uses one slot.

Qwen3.5-9B-FP8-dynamic (RedHatAI): greedy output equals HF transformers (weights dequantized
to bf16, CPU) token for token; 64 tok/s single-stream on lorien.

### GPU speed on ossiriand (2026-12-05, Radeon AI PRO R9700, RDNA4)

Qwen3.5-9B-FP8-dynamic, 2048-token prompts, batch 1/8/32/64: prefill 3328/4099/4077/4038 ->
4234/6953/6955/6937 tok/s, decode 47/233/708/962 -> 52/333/890/1273 tok/s. Changes:
`gated_delta` with 4 threads per state column (register pressure); FP8 per-channel and
per-tensor scales applied once per output; FP8 to the GEMM from 3 rows; a grouped tile order in
both GEMMs (8 row tiles fastest within a group: bf16 lm_head prefill 2.2x); and the float8
path: `VK_EXT_shader_float8` enabled when the driver has e4m3 matrices, activations quantized
per row (`quant_fp8`, vLLM's FP8-dynamic scheme) and multiplied on the float8 units
(`matmul_coop_f8`, about 240 TFLOP/s on prefill shapes, 530-570 GB/s at 8-64 rows).
`ModelOptions::fp8_activations` / `BELLOWS_FP8_ACT=0` turn the last off. Checks: the float8
GEMM matches its reference exactly; greedy output with and without agrees on 3 of 4 prompts
(the 4th diverges, equally correct). Tried and dropped: double-buffered GEMM shared tiles
(slower: occupancy), other GEMM tile shapes, `SPLIT = 8`. Open: single-sequence prefill of
hybrid models (the gated delta rule runs token by token; a chunked form would parallelise it),
and the vLLM comparison against this build. Details on [Performance](guides/performance.md).

## Next

1. ~~Release quench-template~~: done (0.1.7); the local patch is gone.
2. Done: on lorien, Switchboard launches bellows (`VLLM_BINARY`) for Sage's default models, chat and embeddings. Still to do: a Sage chat or eval run through it.
3. Deploy on ossiriand: an image, a homecloud overlay next to vllm, and a Switchboard engine
   choice. Then point Sage at it (the M1 exit criterion).
4. ~~M2 kernel speed~~ (see M2 results); measure against vLLM on ossiriand.
5. ~~M3~~ (see M3 progress); its exit check waits for M5 (Qwen3.5) and ossiriand.
6. ~~M4 features~~ (see M4 progress); its exit check (Sage eval) waits for M6.
7. M5: ~~biases (Bielik), XLM-RoBERTa + `/rerank`, Qwen3.5 hybrid, Qwen3-MoE, vision
   encoder, GGUF, Qwen3.5-9B-FP8 check~~ (see M5 progress, GGUF); ~~a 30B-A3B real-size check~~ (done, see 30B-A3B MoE check); ~~MoE prefill speed~~ (done: the MoE GEMM).
8. Release prep (done, not released): metadata inherited from the workspace (MIT, readme),
   path deps carry `registry = "ennor"`, `.anvil.toml` lists the 10 crates for `anvil release`
   and installs the `bellows` CLI (`.anvil.secret.toml` is the user's, as in quench);
   `cargo package --workspace --registry ennor` verifies every crate from its package.
   Release order: bellows-core, bellows-tokenizer, bellows-vk; bellows-chat, bellows-guide,
   bellows-kernels; bellows-model; bellows-engine; bellows-server; bellows. `Dockerfile`:
   musl build linked dynamically (bellows-vk dlopens libvulkan), runtime alpine:edge with
   Mesa 26.3 RADV + the Vulkan loader, 283 MB, built locally as `bellows:0.1.0` (not pushed);
   on lorien it runs at native speed (Mesa 25.1 of alpine:3.22 was 13% slower to decode and
   2.4x slower to prefill). Runs need `--device /dev/dri` and the render group.

## Risks

* **Qwen3.5 hybrid layers** (gated DeltaNet) need their own recurrent-state kernels and a second
  kind of cache next to KV. This is the largest single architecture item.
* **RADV cooperative-matrix performance on gfx1201** is the ceiling for prefill. M2 starts by
  measuring it with a micro-benchmark before building on it.
* **Feature drift:** forge may start using a vLLM feature bellows lacks. The Switchboard engine
  switch keeps vLLM available until M6.
