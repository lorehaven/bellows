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
| Qwen3.8-27B "IQ3_S" mix (no `IQ3_S` tensors) | 48 tok/s (39 before the int8 matvec) | 45 |

Against llama-server with the 27B's own MTP drafter (`--spec-type draft-mtp --spec-draft-n-max 3`, artificer's setup; 2026-12-05, 128k context, `artificer models bench` and code prompts): llama.cpp generates 103 tok/s, bellows 39 without drafts; prefill of 4.3k and 15.7k-token code prompts is level (957/911 tok/s llama.cpp, 985/932 bellows).

Speculative decoding (`--speculative-config`) with prompt-lookup drafts (`{"method": "ngram", "num_speculative_tokens": k}`) and with the model's MTP head (`{"method": "mtp", ...}`), same 27B and card, greedy, thinking off, decode rate after the first token (2026-12-05; `edit`: rewrite a 250-line Rust file with one rename, 2500 tokens; `prose`: 400 words of new text):

| | Edit | Prose |
|---|---:|---:|
| bellows, no drafts | 37.7 tok/s | 40.5 tok/s |
| bellows, 3 drafts | 87.0 | 39.6 |
| bellows, 4 drafts (default) | 95.6 (72% of drafts accepted) | 39.3 |
| bellows, 5 drafts | 99.0 | 38.1 |
| bellows, MTP head, 2 drafts | 75.7 | 63.7 |
| bellows, MTP head, 3 drafts | 84.5 (86% accepted) | 60.1 |
| bellows, MTP head, 3 drafts, `draft_p_min` 0.5 | 84.4 | 62.8 |
| bellows, MTP head, 4 drafts | 91.6 | 54.8 |
| bellows, MTP head after lookup of 2-4 tokens, 4 drafts, `draft_p_min` 0.5 | 93.0 | 57.6 |
| bellows, MTP head (3, `draft_p_min` 0.5) after lookup of 6-10 tokens (5 drafts) | 115.2 | 63.2 |
| bellows, `{"method": "mtp"}` defaults: head 3 (`draft_p_min` 0.5) after lookup of 5-10 tokens (6 drafts) | 118.2 (91% accepted) | 62.7 |
| the same with int8 activations for IQ3_XXS (`matvec_gguf_q8`) | **159.0** (158.4 on a second run; 91% accepted) | **77.9** (77.3) |
| int8 activations, head 4 drafts | 158.5 | 75.0 |
| llama.cpp with the model's MTP drafter (3 drafts) | 105.4 | 69.2 |

The edit output was the same as without drafts each time. The prose output turned at near ties: after about 1,700 characters with lookup ("such as" against "like") and after 874 with the MTP head ("selecting a median key" against "dividing the keys"); see [engine internals](../crates/bellows-engine/internals.md#speculative-decoding). Prompt lookup only helps output that repeats its input. The MTP head helps everywhere, and lookup first (with long matches only: 2-token matches misfire on new text) adds the edit speed on top. With the int8 matvec (below), bellows is 51% ahead of llama.cpp on code edits and 13% ahead on new text; the edit output was still the same as the f32 path's without drafts.

Where an MTP step goes (`examples/mtp_bench.rs`, 2000 tokens of context, `PROFILE=1`): the 1-row decode pass was 24.1 ms, 3 drafts 7.3 ms (20.4 and 7.0 ms after the IQ3_XXS 1-row path, before the int8 matvec). Each draft is a head pass whose Q6_K LM head (248,320 x 5120, 1.04 GB) takes about 1.5 ms; the head's layer and small kernels the rest. The verify pass grows with its rows (about 27 ms for 3, 34 for 4). The prose gap was in those two: the LM head per draft and the multi-row cost of the IQ3_XXS gate/up matvec. The second is what the int8 matvec closed. Picking on the GPU (`argmax`, 8 bytes read back instead of 1 MB of logits) saved about 0.35 ms per draft. Projecting drafts onto the first 32k token ids would cut the LM head eightfold, but those ids cover only 94-96% of English and code tokens and 65% of Polish, so it was not done.

What makes it pay is that a pass with a few rows costs little more than one: the GGUF matvec builds for 2 to 8 rows compute 4 output columns per thread group, so the rows of x they load serve all 4 (x, 32 bytes per row for 8 weights of 2-9 bytes, was most of what a thread read). Per decode step of the 27B (`bellows bench --batch 1,2,4,5,8 --profile`): 25.2, 27.3, 33.9, 37.3 and 47.3 ms for 1, 2, 4, 5 and 8 rows, where one column per thread group took 25, 30, 44.5, 69 and 74.5 ms (5 rows then ran the 8-row build; builds for 3, 5 and 6 rows exist now too). Batched decoding gains the same way: 166 tok/s at batch 8, was 106. On the kernel alone (`examples/gguf_matvec_bench.rs`), 5 rows of IQ3_XXS 16448 x 5120 take 87 us against 100 for 1 row; bf16 weights (16 bytes per 8) gain nothing and keep one column per thread.

Even so, the gate/up projection (34816 x 5120) still grew with the rows: 94, 156 and 184 us for 1, 3 and 5 rows. Shared-memory x, 8 columns per thread and halving x's loads did not change that, so it was not x traffic but the f32 arithmetic of decoding and multiplying. Int8 activations (llama.cpp's MMVQ approach: `quant_q8` rounds x to int8 in blocks of 32, `matvec_gguf_q8` multiplies on the packed int8 dot instructions, see [Shaders](../crates/bellows-kernels/shaders.md#quant_q8-and-matvec_gguf_q8-int8-activations-for-iq3_xxs)) made it 102 and 102 us for 3 and 5 rows. Per decode step of the 27B (`--context 512`): 20.7, 23, 25, 27 and 32 ms for 1-5 rows, where the f32 path took 21.7, 26, 31.6, 35 and 41. `BELLOWS_Q8=0` turns it off.

Qwen3-30B-A3B-quantized.w4a16 (MoE, 3B active, int4 safetensors; 2026-12-05, `bellows bench --batch 1,8,32 --gen 32`): 69 tok/s decode at batch 1, 188 at batch 8, 311 at batch 32 (219 before the MoE GEMM); prefill of 512-token prompts 3228 tok/s at batch 1 and 6524 at batch 8 (1132 and 1415 before), of a 2048-token prompt 5207. The experts' matmuls ran on the matvec, reading each expert's weight once per 8 pairs; they now run on a cooperative-matrix GEMM (`moe_coop_*`, see [Shaders](../crates/bellows-kernels/shaders.md)) from 1.5 pairs per expert. Greedy output against the matvec path: the same for about 60 tokens of a 1.5k-token summary prompt, then a different word at a near tie (f16 GEMM inputs, as with the dense models' prefill).

Qwen3.5-35B-A3B Q4_K_M GGUF (bartowski; 256 experts, top 8; R9700, 2026-12-06, `bellows bench --prompt-len 1536 --gen 64`), decode tok/s in total by batch: 0.4.0: 48 / 122 / 139 / 149 (batch 1 / 8 / 16 / 32). After three kernel changes: 118 / 380 / 453 / 580 (and 693 at 56). In order of effect: (1) `moe_route` as one workgroup per row instead of one thread looping over all 256 experts `k + 2` times (about 230 us per layer, half of a batch-1 step; 52 -> 105 at batch 1); (2) the matvec's grid sized to the tile bound and its tiles read from a table (`moe_tiles`) rather than found by a prefix sum in each workgroup (398 -> 511 at batch 32 with 1); (3) 2 and 4 pairs per workgroup between 0.5 and 6 pairs per expert, the GEMM only from 6 (511 -> 580 at 32, 639 -> 658 at 48). The profile of `bellows bench --profile` charges a slow kernel to its neighbours' timestamps: with `moe_route` skipped the step took 0.62 s instead of 1.21 s per 64 tokens, yet its own line read 20-44 us. At batch 32 the experts' matvec is still about 70% of the step (about 0.9 ms per layer; reading each touched expert once would take about 0.55 ms at 600 GB/s). The 9B FP8 dense model reads 51 tok/s at batch 1 and 854 at batch 32 on the same card.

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
* **Passes with a few rows** (speculative decoding, small batches): a 5-row pass of the 27B costs 1.5 times a 1-row pass (1.6 before the int8 matvec). Only IQ3_XXS has the int8 path; the 27B's other GGUF types (Q6_K LM head, IQ4_XS, Q8_0) still use f32 x.
* **MTP drafts** each read the whole LM head (1.04 GB on the 27B, about 1.5 ms), so more than 3 drafts per pass costs more than it saves on new text.
* **Small kernels.** On the hybrid models the norms and the gated delta rule are many small dispatches; their launch overhead is most of the gap to llama.cpp on the 27B.
* **Sampling runs on the CPU**: the logits copy and the CPU sampling are most of the host time at batch 32 and above.
* **The 27B's token embedding** is dequantized to bf16 at load (2.5 GB), costing memory, not speed.

## Measuring

* `bellows bench <model> --batch 1,8 --prompt-len 512 --gen 64` for prefill and decode rates; `--context` sets the decode prompt length.
* `bellows bench --profile` prints, after each decode row, the wall time, the GPU busy time and the 12 kernels with the most GPU time (timestamp queries).
* `cargo run --release -p bellows-kernels --example matmul_bench` and `--example attention_bench` time single kernels on model shapes; `--example coop_sweep` (FP8 shapes, `F8=1` for the float8 path) and `--example mlp_bench` (a whole MLP block) are described on [bellows-kernels' Testing](../crates/bellows-kernels/testing.md#examples).
* **Read a profile with care.** The time of a command runs from the previous timestamp, so a small kernel after a heavy one can carry part of its cost (on the 9B, `silu_mul` looked like 11% of batch-64 decode; it was the down projection). Compare runs with and without a command instead.
* **Warm the GPU up.** A card with runtime power management (`/sys/class/drm/card*/device/power/control` = `auto`; ossiriand's R9700 suspends after 5 s idle) wakes at its lowest clock; short benchmarks of separate processes then differ by 20-30%. Run a warm-up pass first and take the best of several.
