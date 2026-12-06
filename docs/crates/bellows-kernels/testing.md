---
title: Testing
parent: bellows-kernels
grand_parent: Crates
nav_order: 9
---

## The crate's tests

`tests/kernels.rs` (default test harness) runs each kernel on the real device and compares it with the CPU reference in [bellows-core](../bellows-core/index.md) (`ops::matmul_t`, `ops::rope_table`, dtype conversions). Run:

```bash
cargo test --release -p bellows-kernels
```

* Every GPU test opens `Context::new(None)` and `Kernels::new`. With `BELLOWS_SKIP_GPU` set (any value) they return immediately and pass; without a usable device they panic in `Context::new(None).unwrap()`.
* Inputs are deterministic pseudo-random values in [-1, 1) (xorshift); weights are rounded through bf16 (or fp8/int4) first, so the reference sees exactly the weights the GPU sees.
* On the dev box (Radeon 7900 XTX) all 19 tests pass (2026-12-06) in about 65 s in release mode (the float8 test skips there); `paged_attention_and_kv_store_match_reference` takes most of it. On ossiriand's R9700 (RDNA4) all 15 then present ran in about 35 s; `argmax_matches_reference` has not run there yet.

| Test | What it checks |
|---|---|
| `spv_matches_sources` | every entry of `SPIRV` recompiles (`glslc --target-env=vulkan1.2 -O -I glsl`) to exactly the committed bytes; skipped when `glslc` cannot be started. Message on failure: `spv/<name>.spv is stale: run scripts/shaders.sh`. Byte equality assumes the shaderc that built `spv/` (2026.4 on lorien): another `glslc` may emit different, equally valid SPIR-V and fail the test; regenerate with `scripts/shaders.sh` then. The test does not run `spirv-val`; the script does |
| `matmul_matches_reference` | `matmul` (Auto) with accumulation on 6 shapes, including `k = 2` (the Basic kernel) and one output column (`n = 1`, 24 and 600 rows: the shared expert's gate) |
| `gate_mul_matches_reference` | `gate_mul` reading a column range of wider gate rows, and `row_gate_mul` (one gate per row), against the CPU within `1e-6` |
| `every_matmul_kernel_matches_reference` | `Basic`, `Matvec`, `Auto` and (with device support) `Coop` on 9 shapes covering 1-8 rows, row blocks past 8, GEMM tile edges in M and N; tolerance `1e-3` (f32 kernels) or `1e-3 + 2e-3 * sqrt(k) * magnitude` (f16 GEMM) |
| `fp8_matmul_matches_reference` | fp8 weights with per-tensor, per-channel and 128 x 128 block scales through `Matvec`, `Auto`, `Coop` |
| `fp8_act_matmul_matches_reference` | the float8 path (skipped without e4m3 cooperative matrices, so it runs only on RDNA4): `quant_fp8` gives each row the scale `max / 448`, every byte the nearest e4m3 to `x / scale` or its neighbour (the rounding goes through f16), zero padding rows with scale 0; then `matmul_fp8_act` matches, to `1e-4` per row, a reference built from the GPU's own bytes and scales. Rows spanning 10^-3 to 10^3 and an all-zero row; 1 to 300 rows, `n` 64 to 512 (272 for an edge tile); per-channel and per-tensor scales, with bias and with accumulation |
| `int4_matmul_matches_reference` | int4 weights with groups, scale and zero, same kinds |
| `moe_matmul_matches_reference` | `moe_matmul` with bf16, fp8 (per-row scale) and int4 (groups of 32) experts: 8 experts of 96 x 256, top 2, 3, 100 and 600 rows routed by `moe_route`, both inputs (`xdiv = top_k` and 1); each pair's output against the CPU (relative `< 2e-3`), from a sentinel-filled `y` so an unwritten pair fails; asserts the matvec ran for 3 rows and the GEMM for 100 and 600 where the device has cooperative matrices (and `BELLOWS_MOE_GEMM` is not `0`: with it, every size runs on the matvec, 600 rows in tiles of 8 pairs) |
| `moe_matmul_fp8_block_scales_match_reference` | FP8 experts with 128 x 128 block scales (a different scale per block), 8 experts of 256 x 256, top 2, for 3, 21 and 100 rows, as above; the GEMM from 21 rows |
| `matmul_bias_matches_reference` | a bias is added once per output, with and without accumulation, by every build |
| `embed_rmsnorm_silu_match_reference` | `embed`, `rmsnorm` and `silu_mul` |
| `argmax_matches_reference` | `argmax` on six rows of 248,321 values (random, a tie, a NaN before the maximum, a peaked row, all NaN): the index equals `ops::argmax`, the probability is the f64 softmax maximum within `1e-4` relative |
| `layernorm_gelu_embed_add_match_reference` | `layernorm` in place, `gelu`, `tanh`, `embed_add` |
| `rope_matches_reference` | `rope` against `bellows-core`'s rotary embedding |
| `qkv_rope_store_matches_reference` | `qkv_rope_store` with and without norms, head sizes 64/128/256, f16 and fp8 caches |
| `paged_attention_and_kv_store_match_reference` | GQA groups 4, 16 and 1 with head sizes 128, 64, 256; modes: plain paged, split across workgroups (scratch), and mixed (`attention_plan` -> `flash_attention` + mapped `paged_attention`); f16 and fp8 caches; shuffled block tables; also `kv_store` and `gather_rows` |
| `bidirectional_flash_attention_matches_reference` | `flash_attention_bidirectional` for three sequences of 300, 5 and 77 rows with interleaved block ids (skipped without a build) |
| `launchers_reject_bad_sizes` | undersized buffers make `matmul`, `paged_attention` and `kv_store` (odd width) return errors; `paged_attention` with `hq = 0`, `moe_matmul` with zero fp8 blocks or int4 group, `kv_store` on `KvFormat::Fp8`, KV pools that are not whole blocks and an embedding table that is not whole rows are errors; so are a rope table, block tables, a `gather_rows` source, conv and delta state that are not whole units, a too-small `moe_matmul` `counts`, `top_k > experts`, and a too-small `moe_combine` `weights`; `attention_plan(.., Some(0))` maps every row |

`matmul_strided_writes_column_ranges`: two bf16 weights writing side by side into one output at 1, 5 and 40 rows (matvec and the prefill path), against `ops::matmul_t`.

Kernels not tested in this crate, and the [bellows-model](../bellows-model/testing.md) tests that run them on the GPU against a CPU reference checked with HF transformers (all need their model in the HF cache):

| Kernels | Covered by |
|---|---|
| GGUF weights (`prepare_gguf`, GGUF matvec and coop, `quant_q8` + `matvec_gguf_q8`) | `tests/gguf.rs` `gpu_kernels_decode_every_type`: all 12 types including IQ4_NL, 10 row counts (1-6, 8, 40, 300, 2048), `Matvec`, and `Coop` where the device has cooperative matrices (no model needed). Where `gguf_int8_activations` holds, the `Matvec` results are compared with a reference computed from x rounded as `quant_q8` rounds it (`q8_round`), to the same `2e-3`; run it again with `BELLOWS_Q8=0` to check the f32 path |
| `conv1d`, `conv_state`, `gated_delta`, `rmsnorm_offset`, `qkv_rope_store_with` with `rot < dim` | `tests/qwen35.rs` `gpu_hybrid_matches_reference` (Qwen/Qwen3.5-0.8B) |
| `conv_state` and `gated_delta` snapshots (speculative passes) | `tests/qwen35.rs` `draft_rows_roll_back_to_the_accepted_state` (bellows-model) |
| `moe_route`, `moe_matmul`, `moe_combine` (bf16) | `tests/moe.rs` `gpu_moe_matches_reference` (yujiepan/qwen3-moe-tiny-random) |
| `moe_coop_gguf` and `moe_matvec_gguf` for every GGUF type | `tests/gguf.rs` `gpu_moe_matmul_every_type`: 4 experts of 40 rows (8 blocks per row from the fixture), top 2, 1, 100 and 600 rows routed by `moe_route`, each pair's output against the CPU dequantization (relative `< 2e-3`, every output written); asserts the GEMM ran for 100 and 600 rows where the device has cooperative matrices (no model needed) |
| `gelu_tanh` | `tests/vision.rs` `vision_matches_transformers` (Qwen/Qwen3.5-0.8B's vision tower) |

The MoE matvec (and, for whole prompts, the MoE GEMM) for FP8, int4 and GGUF experts, both row variants, and the `DeltaNet` kernels' tiled value-head order are covered by bellows-model's `tests/tiny.rs` (`moe_experts_in_every_format_match_the_reference`, `moe_gguf_experts_match_their_twin`, `tiled_value_heads_are_a_permutation`). That test shows tiled order is the HF order with the value heads permuted; that llama.cpp writes Qwen3.5 GGUF files in this order rests on the 9B and 27B GGUF files giving llama.cpp's greedy output.

Not covered by any automated test: grids above the device's y/z workgroup limit.

## Examples

`crates/bellows-kernels/examples/`; they need a device and print GPU timestamps (`Context::set_profiling`):

| Example | Command | What it does |
|---|---|---|
| `matmul_bench` | `cargo run --release -p bellows-kernels --example matmul_bench [kind]` | Times `Matvec` and `Coop` (or only the `kind` given, case-insensitive) on Qwen3-1.7B/8B weight shapes for 1 to 1024 rows; prints µs, GB/s and TFLOP/s. Uses enough weight copies to defeat a 96 MiB last-level cache. Matvec is skipped above 64 rows. |
| `gguf_matvec_bench` | `cargo run --release -p bellows-kernels --example gguf_matvec_bench [type ...]` | Times the GGUF matvec (`MatmulKind::Matvec`) for 1-6 and 8 rows on the 27B's shapes (34816 x 5120, 5120 x 17408, 16448 x 5120), for the ggml type ids given (default 18, 16, 23, 14); IQ3_XXS takes the int8-activation path where the device has it (`BELLOWS_Q8=0` for the f32 one). Random weight bytes (f16 scales kept finite), enough copies to defeat the cache, one warm-up pass; prints µs, GB/s of weights and the time relative to 1 row. |
| `attention_bench` | `cargo run --release -p bellows-kernels --example attention_bench [rows] [keys]` | Times `paged_attention` with scratch (key splits) for 16 q heads, 8 KV heads, dim 128, block size 16, for f16 and fp8 caches; defaults 8 rows, 2048 keys; prints µs and GB/s per pipeline. |
| `elementwise_bench` | `cargo run --release -p bellows-kernels --example elementwise_bench` | Times `silu_mul` at 1 to 2048 rows of 12288. |
| `mlp_bench` | `cargo run --release -p bellows-kernels --example mlp_bench` | One Qwen3.5-9B-shaped MLP block (FP8 per channel: gate_up, `silu_mul`, down) at 1 to 2048 rows, with the time per command. `NO_SILU=1`, `TWICE=1`, `NORM_FIRST=1`, `MATVEC=1` vary the sequence (used to find the profiler caveat below). |
| `coop_sweep` | `cargo run --release -p bellows-kernels --example coop_sweep` | FP8 gate_up (24576 x 4096) and down (4096 x 12288) at the rows in `MS` (default `16,32,64,128`) with `KIND=coop|matvec` (default Auto), or with `F8=1` the float8 path (quantization timed apart). One warm-up submission, then the best of three. |
| `moe_bench` | `cargo run --release -p bellows-kernels --example moe_bench [int4]` | Times `moe_matmul` on Qwen3.5-35B-A3B's expert shapes (256 experts, top 8: gate\|up 1024 x 2048 in `Q4_K`, down 2048 x 512 in `Q6_K`, or both int4 in groups of 32) for 1 to 512 rows; 16 routings from random router logits, cycled, so the experts read change between repetitions; prints µs and µs per pair. With `BELLOWS_MOE_GEMM=0` the matvec at every size (used to check the GEMM threshold). |
| `subgroup_size` | `cargo run --release -p bellows-kernels --example subgroup_size -- <shader.spv>` | Loads a user-supplied SPIR-V (`sgsize.spv`, one binding, spec constant 0 = coop flag) and prints the subgroup size and count the driver uses, with and without cooperative matrices. The shader is not in the repository. |

## Testing code that uses the kernels

* Compare against `bellows-core`'s `ops` on the CPU, as the tests do: round inputs through the storage type first, then allow `1e-3` for f32 kernels and a `sqrt(k)`-scaled tolerance where the GEMM or flash attention computes in f16.
* Use `MatmulKind` via `matmul_with` to force each kernel, and `has_coop()`/`flash_block_rows()` to skip what the device lacks.
* Set `BELLOWS_SKIP_GPU=1` in CI without a GPU and follow the same skip convention in your own tests.

**Reading the timestamps.** Each command's time runs from the previous timestamp, so the command after a heavy one can carry part of its cost: after a GEMM, `silu_mul` showed 230 us where it takes 8 alone, and the down projection after it 4 us. Compare whole sequences (with and without a command) rather than one line of a profile. And warm the GPU up first: an R9700 with runtime power management (`power/control = auto`) suspends after 5 s idle and starts at 600 MHz, which made back-to-back runs of one binary differ by 20-30% until `coop_sweep` added its warm-up.
