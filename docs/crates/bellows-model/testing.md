---
title: Testing
parent: bellows-model
nav_order: 17
---

```bash
cargo test --release -p bellows-model                 # all tests; GPU tests need a Vulkan device
BELLOWS_SKIP_GPU=1 cargo test --release -p bellows-model   # CPU-only parts
```

Use `--release`: the CPU reference models run a whole forward pass in f32 and are slow in debug builds. Tests use the default libtest harness. On lorien (7900 XTX, models in the HF cache) all 47 tests pass with `BELLOWS_REQUIRE_MODELS=1`: 5 unit tests, 42 integration tests (8 of them in `tests/checks.rs`, 10 in `tests/tiny.rs`, 3 in `tests/gguf.rs`), run for this page on 2026-12-05; the integration binaries finish in 0.1 s (`gguf`, `moe`) to about 6 s (`vision`).

## Test files

| File | Tests | Needs | Checks |
|---|---|---|---|
| `src/gguf.rs` (unit) | `ksigns_match_ggml`, `shard_names`, `q8_0_and_slots` | nothing | `ksign` against the first entries of ggml's `ksigns_iq2xs`; split-file names (`...-00002-of-00004.gguf` gives 4 shards from `00001`; a plain name gives itself); a hand-built `Q8_0` block decodes and two blocks become 72 slot bytes |
| `src/gguf_model.rs` (unit) | `llama_rows_unpermute` | nothing | the llama q/k row permutation for 1 and 2 heads |
| `src/gguf_model.rs` (unit) | `rope_freqs_become_llama3_scaling` | nothing | `rope_freqs` factors made from the Llama 3.1 and 3.2 settings give back an equal llama3 table; non-llama3 factors and a wrong count are refused |
| `tests/gguf.rs` | `blocks_decode_as_gguf_py` | nothing | `GgmlType::dequantize` of every fixture block equals gguf-py's values within `1e-6` relative |
| | `gpu_kernels_decode_every_type` | GPU | for each fixture type, a 37-row weight (rows of 3 blocks, rotations of the fixture's blocks) through `Kernels::matmul_with` in the matvec kernel and, where the device has cooperative matrices, the GEMM, for m = 1, 5, 8, 40, 300, 2048, against the CPU dequantization: relative error `< 2e-3`; asserts every fixture type (12, IQ4_NL included) x 6 row counts x kernels ran |
| | `gpu_moe_matmul_every_type` | GPU | for each fixture type, 4 experts of 40 rows (8 blocks per row) through `moe_route` and `Kernels::moe_matmul` for 1, 100 and 600 rows (top 2), each pair's output against the CPU dequantization: relative error `< 2e-3`, every output written; the GEMM must have run for 100 and 600 rows where the device has cooperative matrices |
| `tests/checks.rs` | `sliding_window_is_read_unless_disabled`, `bad_mrope_section_is_an_error`, `fp8_block_size_comes_from_the_config_or_128`, `gptq_is_named_as_unsupported`, `safetensors_headers_are_validated`, `gguf_tensor_bounds_are_checked`, `resolve_finds_directories`, `error_is_send_sync_and_clone` | nothing (small generated `config.json`, `model.safetensors` and `.gguf` files under the target dir) | `sliding_window` read for Mistral and ignored with `use_sliding_window: false`; a non-integer `mrope_section` is an error; FP8 block sizes from `weight_block_size` or 128 x 128, an ambiguous grid refused, a grid that does not fit the configured size refused; a `qweight` with `g_idx` refused as GPTQ; safetensors headers: offsets past the file, a size that does not match the shape, an end offset that wraps around u64, a shape whose byte count overflows, non-JSON and non-object headers, an unknown dtype, a header length past the file; GGUF: a tensor past the file, an offset that wraps, dims whose product overflows; `resolve` of a model directory and of an unknown id; `Error` is `Send + Sync + Clone` |
| `tests/qwen3.rs` | `batched_paged_forward_matches_reference` | GPU, `Qwen/Qwen3-Embedding-0.6B` (or `BELLOWS_TEST_MODEL`) | two prompts in one batch over scrambled block tables (`[17, 3, 30]`, `[5, 39, 0, 21, 8]`, blocks of 4, a pool of 40): A's hidden state (cosine `> 0.9999`) and B's logits (same argmax, relative difference `< 4e-3`) against the CPU reference; the same with prefill chunks and a decode in separate passes; a block outside the pool and an uncovered position are refused |
| | `kv_pool_follows_memory_budget` | same | the smallest `gpu_memory_utilization` of 0.1, 0.2, 0.3, 0.5 that loads gives at least 16 blocks, 0.1 more gives more blocks, and 0.01 fails to load |
| `tests/qwen35.rs` | `draft_rows_roll_back_to_the_accepted_state` | GPU + `Qwen/Qwen3.5-0.8B` | speculative passes (`draft_rows` 3, one draft area): draft rows give the logits of plain one-token decoding (same argmax, within `4e-3` relative), and after `rewind` to row 1 or row 0 decoding goes on as plain decoding does; full acceptance needs no rewind; 5 rows with a draft area and a rewind past the snapshots are refused. A rewind to the wrong row fails it (0.14 relative) |
| `tests/qwen35.rs` | `mtp_head_drafts_the_greedy_continuation` | GPU + `Qwen/Qwen3.5-0.8B` | the MTP head ([`mtp_draft`](api-dense.md#densemodelmtp_draft)), fed every row from the prompt on, drafts 3 tokens after each of 41 greedy decoding steps: at least half the first drafts match the next greedy token (39 of 40 at writing; depth 2 and 3: 37 of 39, 35 of 38). With the head's two inputs swapped it is 0 of 40, so a wiring mistake fails it. The head is checked against greedy decoding only, not against a reference implementation |
| `tests/qwen35.rs` | `reference_matches_transformers` | `Qwen/Qwen3.5-0.8B` (CPU only) | CPU reference logits against HF transformers f32 logits (`tests/data/qwen35_0p8b_logits.json`): same argmax, top-10 and first-8 logits within `2e-2` |
| | `gpu_hybrid_matches_reference` | GPU, same model | two sequences in one pass with state slots `[2, 0]`, then the same prompts in four passes (chunks, a lone chunk, decode) with slots `[3, 1]`: argmax equal and relative difference `< 4e-3`; a batch without state slots is refused |
| | `too_many_state_slots_are_refused` | GPU, same model | `max_seqs` 100,000 is refused with "the recurrent state of 100000 sequences takes ..." and a `--max-num-seqs` that fits; that value loads |
| `tests/tiny.rs` | `quantized_formats_dequantize_and_match_the_reference` | GPU (the dequantization checks run without) | a generated 3-layer qwen3 checkpoint (hidden 128, vocab 512) mixing FP8 per-tensor, per-channel and 128 x 128 block scales, compressed-tensors int4 symmetric and asymmetric, and AWQ: every weight dequantizes to exactly the values the test computed when writing it; GPU logits within 5e-3 of the CPU reference, same argmax, 3 prompts |
| `tests/tiny.rs` | `fp8_activations_stay_close_to_the_reference` | GPU with float8 cooperative matrices (RDNA4; skipped elsewhere) | the same generated checkpoint, loaded with `fp8_activations` on: the prompt rows are quantized to e4m3 before every per-channel or per-tensor FP8 weight. Argmax equal to the CPU reference for 3 prompts and logits within 0.15 relative (0.026-0.072 measured on the R9700): a tiny random model passes every rounding through three layers, so the bound is loose; the GEMM itself is checked exactly in bellows-kernels |
| | `fp8_kv_cache_stays_close` | GPU | `KvFormat::Fp8`: cosine > 0.999 to the reference, same argmax, whole prompt and 7-row chunks |
| | `long_passes_are_split_into_submissions` | GPU | a 1,100-row pass through 4 layers (submissions of 3 and 1 layers) within 2e-3 of the reference |
| | `llama3_rope_and_mistral_window` | GPU | llama with llama3 rope scaling (original context 32, so the prompt reaches the scaled band) and mistral within its 64-token window match the reference within 2e-3; `max_model_len` 128 with the window is refused |
| | `gguf_file_matches_its_safetensors_twin` | GPU (the tensor checks run without) | a llama GGUF with F32, F16, BF16 and Q8_0 tensors and permuted q/k rows: every HF tensor read from it equals its F32 safetensors twin, the configs agree; the GPU on the GGUF is within 1.5e-2 of the reference on the twin (F32/F16 weights are bf16 on the GPU; the twin on the GPU lands as far) |
| | `moe_experts_in_every_format_match_the_reference` | GPU (the dequantization checks run without) | six 2-layer `qwen3_moe` checkpoints (8 experts, top 2), experts in bf16, FP8 block/per-channel, int4 symmetric/asymmetric and AWQ (gate/up and down in different formats): experts dequantize exactly; GPU vs reference for 8 prompts, whole (42 pairs: the expert GEMM where the device has cooperative matrices, else the 8-pairs-per-workgroup matvec) and in chunks of 5 and 1 (the one-pair matvec), within 5e-3 with the same argmax. Two prompts per case may be off: a router near-tie (two experts within the GPU's rounding) flips the choice in about one prompt in 30, whatever the format, by ~0.3 when it is on the compared last token; the GEMM's f16 inputs flip `tiny_moe_3_2` seed 7 (0.33), as an fp8 KV cache does on the matvec path (0.35), beside its seed-4 tie. A planted format bug put all 8 off; the other prompts stay near 1e-3 |
| | `moe_gguf_experts_match_their_twin` | GPU (the tensor checks run without) | a `qwen3moe` GGUF with stacked `ffn_*_exps` (Q8_0/F16, BF16/Q8_0): each expert read from the stack equals the twin's, configs agree; GPU on the GGUF vs reference on the twin as above (1.5e-2) |
| | `tiled_value_heads_are_a_permutation` | GPU (the reference check runs without) | a hybrid `qwen3_5_text` model (DeltaNet layer with 2 key and 4 value heads of 128, then attention) written in HF order and with its value heads in llama.cpp's tiled order (`bellows_v_heads_tiled`): the reference gives the same logits (1e-5), the GPU matches it for both, whole and token by token (2e-3). Ignoring the flag on the GPU fails it |
| | `an_oversized_workspace_names_the_options` | GPU | `max_batch_tokens` 50,000,000 is refused before allocating, naming `--max-num-batched-tokens` and `--max-num-seqs` |
| `tests/moe.rs` | `reference_matches_transformers` | `yujiepan/qwen3-moe-tiny-random` (CPU only) | `moe_layers == [false, true]`; logits against HF transformers (`tests/data/qwen3_moe_tiny_logits.json`) within `1e-3` |
| | `gpu_moe_matches_reference` | GPU, same model | two sequences prefilled together, then decoded one token each per pass: argmax equal, relative difference `< 4e-3` |
| `tests/encoder.rs` | `reranker_matches_reference` | GPU, `BAAI/bge-reranker-v2-m3` (or `BELLOWS_TEST_ENCODER`) | the reference scores a relevant pair at least 3 above an unrelated one; three sequences (one longer than a flash block) in one GPU batch within `0.05` of the reference; a sequence split across passes is refused |
| `tests/vision.rs` | `smart_resize_matches_hf_rules` | nothing | five `smart_resize` cases (kept, rounded ties-to-even, raised to the minimum, lowered to the maximum, aspect ratio over 200 refused) |
| | `vision_matches_transformers` | `Qwen/Qwen3.5-0.8B`; GPU for the last part | preprocessing of `picture.png` (grid, pixel samples within `1e-5`, pixel sum within `1e-2`); CPU tower output samples within 1% of HF's mean magnitude; GPU tower against the CPU one: cosine `> 0.9999`, relative difference `< 1e-2` |
| | `mrope_positions_of_the_prompt` | same model (config only) | (t, h, w) positions of the fixture prompt with an 8 x 10 merged grid, `delta`, and refusal when an image is missing |
| | `image_prompt_matches_transformers` | same model; GPU for the last part | the CPU text model with CPU tower embeddings and 3D positions against HF's logits (argmax, top-10 within `5e-2`); the GPU model via `prepare_images`, fed in two passes split inside the image (`Batch::embeds`, `Batch::rope3`), against the CPU logits within `1e-2` |

Tolerances in the tests come from f16 KV cache and f16 staging in the GEMM against the f32 reference (`tests/qwen3.rs`: "Qwen3 0.6B lands under 2e-3; Bielik 4.5B (60 layers, large k biases) near 2.6e-3").

Not covered by any test: `F16`/`BF16`/`F32` GGUF tensors, a real GGUF file end to end (`Gguf::open`, `config_json`, `tensor_map`, transforms; the project checked these by hand against llama.cpp), float8 and int4 checkpoints, `Linear::stack`/`rows` edge cases, the safetensors header checks, `resolve`, the fp8 KV cache in this crate, Llama/Mistral/Qwen2 models, the recurrent-state refusal and its `--max-num-seqs` advice, and submission splitting (only reachable with large batches).

## Requirements and skipping

* **Models** are looked up with [`resolve`](api.md#resolve) in the HF cache (`$HF_HUB_CACHE`, `$HF_HOME/hub` or `~/.cache/huggingface/hub`); nothing is downloaded. A test whose model is missing prints `skipped: <model> is not available` and **returns early and passes**, unless `BELLOWS_REQUIRE_MODELS` is set: then it fails, so a CI run that has the models cannot pass by skipping them.
* **GPU**: tests that need one call `bellows_vk::Context::new(None).unwrap()` and panic without a usable Vulkan device unless `BELLOWS_SKIP_GPU` is set. The device is the first discrete GPU, then the first integrated GPU, then device 0, unless `BELLOWS_DEVICE` names an index. The encoder and the vision tower need cooperative-matrix flash-attention builds for their head dims.
* Models used: `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3.5-0.8B`, `yujiepan/qwen3-moe-tiny-random`, `BAAI/bge-reranker-v2-m3`.

### Environment variables

| Variable | Effect |
|---|---|
| `BELLOWS_SKIP_GPU` | When set (any value), every GPU part is skipped: `tests/qwen3.rs` and `tests/encoder.rs` skip entirely (their `model_dir()` returns `None`); the other files skip only their GPU tests or GPU halves. |
| `BELLOWS_REQUIRE_MODELS` | When set (any value), a missing model or tokenizer fails the test instead of skipping it (every crate's model tests honour it). |
| `BELLOWS_TEST_MODEL` | Hub id or directory for `tests/qwen3.rs` instead of `Qwen/Qwen3-Embedding-0.6B` (any decoder the CPU reference can run). |
| `BELLOWS_TEST_ENCODER` | Hub id or directory for `tests/encoder.rs` instead of `BAAI/bge-reranker-v2-m3`. |
| `HF_HUB_CACHE`, `HF_HOME`, `HOME` | Where `resolve` looks for the models. |
| `BELLOWS_DEVICE` | Device index (bellows-vk). |

The token ids in `tests/qwen3.rs`, `tests/qwen35.rs` and `tests/encoder.rs` are fixed tokenizations of short English texts; with `BELLOWS_TEST_MODEL` they must still be valid ids of the other model's vocabulary.

## Fixtures (`tests/data/`)

| File | Content | How it was produced |
|---|---|---|
| `gguf_blocks.json` | 11 entries keyed by type (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`): `raw` (three blocks, hex), `values` (gguf-py's dequantized values: 96 or 768), `from` (the source tensor) | The module comment says: three blocks of each type, from real model files or gguf-py's quantizer, with gguf-py's dequantized values. `from` names a tensor of a real model (`output.weight`, `token_embd.weight`, `blk.0.attn_gate.weight`, `blk.0.ssm_alpha.weight`, `blk.0.ssm_beta.weight`, `blk.0.ffn_down.weight`, `blk.20.ssm_ba.weight`) or `random` (`Q4_0`, `Q4_1`, `Q5_1`: quantized by gguf-py). The generating script is not in the repository. |
| `qwen35_0p8b_logits.json` | `tokens` (18 ids), `logits_first8`, `top_ids`, `top_vals` (10 each), `argmax` | HF transformers in f32 on Qwen3.5-0.8B (module comment); script not in the repository |
| `qwen3_moe_tiny_logits.json` | `tokens` (13 ids), `logits_first8`, `top_ids`, `top_vals` | HF transformers in f32 on yujiepan/qwen3-moe-tiny-random; script not in the repository |
| `qwen35_vision.json` | the chat `text`, `input_ids` (101 ids), `grid`, `pixels_shape`, `pixels_head`, `pixels_row7`, `pixels_sum`, `pixels_abs_sum`, `vision_shape`, `vision_head`, `vision_row5`, `vision_abs_mean`, `top_ids`, `top_vals`, `greedy` (30 ids) | HF transformers' processor and model on `picture.png` with Qwen/Qwen3.5-0.8B; `pixels_abs_sum`, `pixels_shape`, `vision_shape` and `greedy` are not used by the tests |
| `picture.png` | 320 x 256 RGB PNG (1788 bytes) | the image of the vision tests (16 x 20 patches of 16, an 8 x 10 merged grid) |

## The CPU reference

[`ReferenceModel`](api-reference.md), [`ReferenceEncoder`](api-encoder.md#referenceencoder) and [`ReferenceVision`](api-vision.md#referencevision) run the same networks on the CPU in f32, straight from the checkpoint, with `bellows_core::ops` (`matmul_t`, `rmsnorm`, `layernorm`, `attention`, `attention_bidirectional`, rotary tables). They follow the GPU op order, so their results agree with the GPU to float rounding, and they are compared with HF transformers where the fixtures exist. The chain of trust is: HF transformers (fixture) -> CPU reference -> GPU path. The reference decoder runs the whole sequence from position 0 without a cache, `DeltaNet` token by token as HF's recurrent form, MoE with torch's top-k tie order.

## Testing code built on this crate

* Compare against `ReferenceModel` with your model, as `tests/qwen3.rs` does: load the reference, compute the expected logits, `drop` it, then load `DenseModel` with small options (`max_model_len: 64`, `max_batch_tokens: 32`, `max_seqs: 4`, `block_size: 4`, `kv_blocks: Some(40)`) so the test does not take the GPU's memory.
* Use scrambled, interleaved block tables to catch block-table bugs, and run the same prompts once whole and once in chunks.
* Gate GPU tests on `BELLOWS_SKIP_GPU` and model tests on `resolve(...).ok()`, like the crate does.
* `examples/mtp_bench.rs` times the MTP head on a model with one (a GGUF path or a model id): a prefill of `context` tokens (fed to the head too), then `reps` times one decode pass and one `mtp_draft` of `drafts` tokens; prints the wall time of each, and with `PROFILE=1` the GPU time per kernel. `cargo run --release -p bellows-model --example mtp_bench -- <model> [context 2000] [drafts 3] [reps 40]`. The 27B on lorien: decode pass 24.1 ms, 3 drafts 7.3 ms (the Q6_K LM head is about 1.5 ms of each draft).
* `examples/preprocess.rs` writes the decoded RGBA (`<out>.rgba`) and the patches (`<out>.patches`, f32 LE) of an image for comparison with HF's processor: `cargo run --release -p bellows-model --example preprocess -- <model dir> <image> <out prefix>`; it prints `{width}x{height} grid [t, h, w]`.
