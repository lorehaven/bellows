---
title: Recipes
parent: bellows
grand_parent: Command-line tool
nav_order: 3
---

End-to-end sessions with the commands. The numbers are from lorien (Radeon RX 7900 XTX, RADV, Mesa 26.3) and are examples, not guarantees.

## Check that the GPU works

```bash
bellows devices
```

The first discrete GPU is the default. If the list is empty or the command fails with a loader error, install the Vulkan driver (Mesa `vulkan-radeon` on Arch, `mesa-vulkan-ati` on Alpine) and the loader (`vulkan-icd-loader` / `vulkan-loader`).

## Try a model before serving it

```bash
hf download Qwen/Qwen3-0.6B
bellows generate Qwen/Qwen3-0.6B "Write a haiku about autumn rain." --chat --max-tokens 128
```

`--chat` applies the model's template; drop it to continue raw text.

## Serve a model the way forge runs vLLM

```bash
bellows serve Qwen/Qwen3-8B-FP8 --port 8001 --served-model-name qwen3-8b \
  --max-model-len 16384 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
curl -s localhost:8001/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}]}'
```

Wait for `INFO:     Application startup complete.` on standard error, or poll `GET /health`.

## Serve a GGUF file

```bash
bellows serve /models/Qwen3.5-9B-IQ4_XS-4.20bpw.gguf --served-model-name qwen3.5-9b \
  --max-model-len 32768 --max-num-seqs 16
```

GGUF metadata gives the training context (262 144 tokens for Qwen3.5), which is usually more KV cache than the GPU holds: set `--max-model-len`. Hybrid models (Qwen3.5) keep a recurrent state per sequence: lower `--max-num-seqs` if loading says so (on a 24 GB card the 27B IQ3_S fits about 44).

## Share the GPU with a desktop

```bash
bellows serve Qwen/Qwen3-4B --gpu-memory-utilization 0.6 --gpu-memory-reserve 2 --gpu-priority low
```

`--gpu-memory-reserve` keeps 2 GiB free beyond what other processes already hold; loading refuses rather than pushing them out of VRAM. `low` priority lets the compositor's work go first.

## Embeddings and reranking

```bash
bellows serve Qwen/Qwen3-Embedding-0.6B --runner pooling --convert embed --port 8002
bellows serve BAAI/bge-reranker-v2-m3 --port 8003      # an encoder: served as a classifier
```

One-off vectors without a server:

```bash
bellows embed Qwen/Qwen3-Embedding-0.6B --prefix "Instruct: Given a query, retrieve relevant passages\nQuery: " "what is bellows?"
```

## Measure a model

```bash
bellows bench Qwen3.5-9B-IQ4_XS-4.20bpw.gguf --batch 1,8 --gen 32
bellows bench Qwen3.5-9B-IQ4_XS-4.20bpw.gguf --batch 1 --gen 32 --profile
```

`--profile` shows which kernels take the GPU time; with GPU busy near 100% of the wall time, the run is GPU-bound.
