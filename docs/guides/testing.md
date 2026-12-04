---
title: Testing
parent: Guides
nav_order: 7
---

How bellows is tested. Every crate's own testing page lists its tests; this page is the overview.

## Running

```bash
cargo test --workspace           # or: anvil test / cargo nextest run --workspace
cargo clippy --workspace --all-targets
```

Tests that need a model skip themselves (print `skipped: <model> is not available` and pass) when the model is not in the Hugging Face cache; tests that need a GPU skip when `BELLOWS_SKIP_GPU=1` is set (without it and without a device they fail). A green run on a machine without the models is therefore weaker than it looks: run on lorien with the models below and `BELLOWS_REQUIRE_MODELS=1`, which turns every such skip into a failure:

```bash
BELLOWS_REQUIRE_MODELS=1 cargo test --release --workspace
```

On lorien on 2026-12-04 this ran 109 tests, all passing.

| Variable | Used by | Meaning |
|---|---|---|
| `BELLOWS_SKIP_GPU` | GPU tests | Skip every test that opens a device. |
| `BELLOWS_REQUIRE_MODELS` | every test that needs a model or tokenizer | Fail instead of skipping when it is missing. |
| `BELLOWS_TEST_MODEL` | `bellows-model` `qwen3` test | A model directory instead of `Qwen/Qwen3-Embedding-0.6B`. |
| `BELLOWS_TEST_ENCODER` | `bellows-model` `encoder` test | A model directory instead of `BAAI/bge-reranker-v2-m3`. |
| `BELLOWS_QWEN3_TOKENIZER` | `bellows-tokenizer` tests | A `tokenizer.json` instead of the cached Qwen3 one. |
| `BELLOWS_DEVICE` | all GPU tests | Which device to open. |

Models the tests use from the cache: Qwen/Qwen3-Embedding-0.6B, Qwen/Qwen3.5-0.8B, yujiepan/qwen3-moe-tiny-random, BAAI/bge-reranker-v2-m3, and the tokenizers of the models in `bellows-tokenizer/tests/data`.

## How correctness is checked

Bellows is checked in layers, each against something independent:

1. **Number formats and CPU operations** (`bellows-core`): unit tests against hand-computed values.
2. **Kernels against the CPU** (`bellows-kernels`): every kernel's GPU output against the `bellows-core` reference operation, on the shapes the models use, within a tolerance per kernel. GGUF: every block type against gguf-py's dequantization (`tests/data/gguf_blocks.json`), then the GPU matmul for 11 types × 6 batch sizes × both kernel paths.
3. **The CPU reference model against HF transformers** (`bellows-model`): logits saved from transformers in f32 (`tests/data/*.json`) for Qwen3.5 (text and vision) and Qwen3-MoE.
4. **The GPU model against the CPU reference model**: prefill and decode logits for each architecture.
5. **Tokenizers and templates against HF**: token ids from `tokenizers` for test texts in several scripts (`bellows-tokenizer/tests/data`), and chat-template renders from `transformers` (`bellows-chat/tests/data`).
6. **The engine and the server** (`bellows-engine`, `bellows-server`): scheduling, prefix caching, sampling statistics, and the HTTP API's requests, responses and errors.
7. **Whole models against other engines**, by hand: greedy output token for token against llama.cpp (GGUF) and HF transformers (FP8, int4); see [Supported models](models.md#checked-against-reference-implementations).

llama.cpp and vLLM are used as reference implementations only; bellows does not link or call them.

## Not covered

* Real hardware beyond lorien's 7900 XTX (ossiriand's RDNA4, other vendors).
* The comparison with vLLM's output and speed on the same GPU.
