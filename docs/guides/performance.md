---
title: Performance
parent: Guides
nav_order: 6
---

Measured throughput and what limits it. Every number here was measured on lorien (Radeon RX 7900 XTX, 24 GB, RADV, Mesa 26.3) with `bellows bench` unless noted; run it yourself with [`bellows bench`](../cli/bellows/commands.md).

## Results

Qwen3-1.7B, bf16 (`bellows bench Qwen/Qwen3-1.7B --batch 1,8,32,64 --gen 64`; prefill of 512-token prompts, decode of 64 tokens after a 16-token prompt):

| Batch | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 1 | 11916 | 178 |
| 8 | 16902 | 992 |
| 32 | 17110 | 2195 |
| 64 | 17072 | 3538 |

2048-token prompts prefill at about 14k tok/s. Decode after 2048 tokens of context: 155 tok/s (batch 1), 620 tok/s (batch 8).

GGUF, decode at batch 1, against llama.cpp's `llama-server` on the same card:

| Model | Bellows | llama.cpp |
|---|---:|---:|
| Qwen3.5-9B IQ4_XS | 98-107 tok/s (291 at batch 8) | 109 |
| Qwen3.8-27B "IQ3_S" mix (no `IQ3_S` tensors) | 39 tok/s | 45 |

Qwen3-30B-A3B-quantized.w4a16 (MoE, 3B active, int4 safetensors): 70 tok/s decode at batch 1, 190 at batch 8; prefill only 1136 tok/s (batch 1) and 1421 (batch 8), far below the dense models: the MoE prefill path is the next thing to speed up.

The container image runs at the native binary's speed (with Mesa 26.3; see [Deployment](deployment.md)).

Not measured yet: a comparison with vLLM on the same GPU (vLLM's ROCm build does not start on lorien; the run on ossiriand needs a go-ahead), and anything on ossiriand's RDNA4.

## What limits it

* **Decode is memory-bound.** Each step streams every weight once. The matrix-vector kernels reach 730-915 GB/s of the card's 960 GB/s on bf16; the 27B's IQ3_XXS kernel about 515 GB/s. At larger batches reading the KV cache becomes a large share (about 45% of a batch-8 step at 2048 tokens of context).
* **Prefill is compute-bound** and runs on the cooperative-matrix GEMM (40-66 TFLOP/s on the large shapes). The Mesa version matters: RADV's compiler in Mesa 25.1 made prefill 2.4x slower.
* **Small kernels.** On the hybrid models the norms and the gated delta rule are many small dispatches; their launch overhead is most of the gap to llama.cpp on the 27B.
* **Sampling runs on the CPU**: the logits copy and the CPU sampling are most of the host time at batch 32 and above.
* **The 27B's token embedding** is dequantized to bf16 at load (2.5 GB), costing memory, not speed.

## Measuring

* `bellows bench <model> --batch 1,8 --prompt-len 512 --gen 64` for prefill and decode rates; `--context` sets the decode prompt length.
* `bellows bench --profile` prints, after each decode row, the wall time, the GPU busy time and the 12 kernels with the most GPU time (timestamp queries).
* `cargo run --release -p bellows-kernels --example matmul_bench` and `--example attention_bench` time single kernels on model shapes.
