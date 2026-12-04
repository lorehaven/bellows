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

### ossiriand (Radeon AI PRO R9700, RDNA4)

Qwen3.5-9B-FP8-dynamic (hybrid: gated attention + gated `DeltaNet`, FP8 per-channel weights), `bellows bench RedHatAI/Qwen3.5-9B-FP8-dynamic --batch 1,4,8,32,64 --prompt-len 2048 --gen 64 --context 512 --max-batch-tokens 8192 --gpu-memory-utilization 0.85`; prefill of 2048-token prompts, decode of 64 tokens after 512, in tok/s:

| Batch | Prefill, 0.1.0 | Prefill, now | Decode, 0.1.0 | Decode, now |
|---:|---:|---:|---:|---:|
| 1 | 3328 | 4234 | 47 | 52 |
| 4 | | 6971 | | 182 |
| 8 | 4099 | 6953 | 233 | 333 |
| 32 | 4077 | 6955 | 708 | 890 |
| 64 | 4038 | 6937 | 962 | 1273 |

What changed, in the order it was measured (each step's effect at batch 64 unless said):

1. `gated_delta` with 4 threads per state column instead of one (register pressure): decode 962 -> 1127.
2. FP8 weights scaled once per output, not per weight, in the matvec and the f16 GEMM.
3. FP8 weights to the GEMM from 3 rows (the FP8 matvec was bound by its `x` loads): batch-8 decode 244 -> 314.
4. FP8 activations on the float8 matrix units (`quant_fp8` + `matmul_coop_f8`), with the grouped tile order: prefill about 4,800 -> 6,950, decode 1,177 -> 1,273. `BELLOWS_FP8_ACT=0` gives back step 3's numbers. Greedy output of 4 prompts with and without: 3 identical, the 4th diverging after a few lines and as correct.
5. The grouped tile order in the f16 GEMM too (bf16 and int4 prefill, every lm_head): on bf16 shapes at 1024 rows, lm_head 151936 x 2048 12.05 -> 5.48 ms and gate_up 24576 x 4096 3.58 -> 2.12 ms.

Single-sequence prefill (batch 1) gains least: one long sequence's gated delta rule runs token by token in one workgroup per head. vLLM on the same card measured about 6-7k tok/s prefill and 1,289 tok/s aggregate decode for 64 parallel requests (2026-12-04, through the inference gateway), so this build is about on par at batch 8 and up. *Unverified:* the methods differ (HTTP clients for vLLM, `bellows bench` here), and vLLM was not re-measured against this build.

## What limits it

* **Decode is memory-bound.** Each step streams every weight once. The matrix-vector kernels reach 730-915 GB/s of the card's 960 GB/s on bf16; the 27B's IQ3_XXS kernel about 515 GB/s. At larger batches reading the KV cache becomes a large share (about 45% of a batch-8 step at 2048 tokens of context).
* **Prefill is compute-bound** and runs on the cooperative-matrix GEMM (40-66 TFLOP/s on the large shapes on RDNA3; up to about 115 on bf16 with the grouped tile order on the R9700, and about 240 with FP8 weights and activations on its float8 units). The Mesa version matters: RADV's compiler in Mesa 25.1 made prefill 2.4x slower.
* **Small kernels.** On the hybrid models the norms and the gated delta rule are many small dispatches; their launch overhead is most of the gap to llama.cpp on the 27B.
* **Sampling runs on the CPU**: the logits copy and the CPU sampling are most of the host time at batch 32 and above.
* **The 27B's token embedding** is dequantized to bf16 at load (2.5 GB), costing memory, not speed.

## Measuring

* `bellows bench <model> --batch 1,8 --prompt-len 512 --gen 64` for prefill and decode rates; `--context` sets the decode prompt length.
* `bellows bench --profile` prints, after each decode row, the wall time, the GPU busy time and the 12 kernels with the most GPU time (timestamp queries).
* `cargo run --release -p bellows-kernels --example matmul_bench` and `--example attention_bench` time single kernels on model shapes; `--example coop_sweep` (FP8 shapes, `F8=1` for the float8 path) and `--example mlp_bench` (a whole MLP block) are described on [bellows-kernels' Testing](../crates/bellows-kernels/testing.md#examples).
* **Read a profile with care.** The time of a command runs from the previous timestamp, so a small kernel after a heavy one can carry part of its cost (on the 9B, `silu_mul` looked like 11% of batch-64 decode; it was the down projection). Compare runs with and without a command instead.
* **Warm the GPU up.** A card with runtime power management (`/sys/class/drm/card*/device/power/control` = `auto`; ossiriand's R9700 suspends after 5 s idle) wakes at its lowest clock; short benchmarks of separate processes then differ by 20-30%. Run a warm-up pass first and take the best of several.
