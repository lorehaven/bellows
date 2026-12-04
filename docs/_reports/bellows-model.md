# Gap report: bellows-model

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * Mixed-type GGUF expert tensors: a MoE layer whose experts differ in type is refused at load (`layer <l>: expert gate/up tensors of different types ...`) instead of being read as one weight.
> * Stale texts: the crate doc (`lib.rs`), the `dense.rs` module doc, the misplaced `SUBMIT_ROWS` doc line, and the "quantization arrives in M3" error text.
> * Item 2: FP8 block sizes come from `quantization_config.weight_block_size`, else 128 x 128 when the grid matches; any other grid is refused (never derived).
> * Item 3: `EncoderModel::forward` refuses a block table longer than `max_blocks_per_seq`; `EncoderModel::load` refuses zero options.
> * Item 4: `ReferenceModel` maps tiled value heads to key head `vh % k_heads` (*unverified*: no tiled GGUF test).
> * Item 5: an explicit `kv_blocks` is checked against the room and `max_storage_buffer_range`; the encoder checks its pools and weights against the room (and one buffer) before allocating; `VisionTower::encode` refuses an image whose scratch exceeds the free memory the driver reports.
> * Item 6: `ModelConfig::sliding_window` (unless `use_sliding_window: false`) caps `max_model_len`; `DenseModel::load` refuses a longer one. `hidden_act` of decoders is still not checked.
> * Item 7: GPTQ (a `qweight` with `g_idx`) is refused by name.
> * Item 8: a non-integer `mrope_section` is a `Format` error.
> * Item 9: `nextn_predict_layers >= block_count` is a `Format` error.
> * Item 10: arrays nested deeper than 4 levels get their own message.
> * Item 11 (section 3): only a missing file means "no vision tower"; other read errors are `Io`.
> * Item 12 (section 3): `EncoderConfig` refuses a `pad_token_id` that leaves no positions; a short token-type table is a `Format` error.
> * Item 13 (section 3): model tests print `skipped: ...` and fail under `BELLOWS_REQUIRE_MODELS`.
> * Item 14 (section 3, part): IQ4_NL is covered (fixture from gguf-py, CPU and GPU).
> * Tests: `tests/checks.rs` (4 CPU tests on generated files).
> * Section 1 item 11: checked: the 27B file's tensors are IQ3_XXS (319), IQ2_XXS (39), IQ4_XS (37), Q5_K, Q6_K, Q8_0 and F32; "IQ3_S" names the mix. The pages say so. Item 12 needs no change (the brief, not the code).
> * Item 15: `Error` derives `Clone, PartialEq, Eq` and is `Send + Sync` (`error_is_send_sync_and_clone`).
> * Item 14, in part: safetensors header validation, `resolve` and GGUF tensor bounds are tested (`tests/checks.rs`). Writing those tests found that both readers checked bounds with wrapping arithmetic: a crafted `data_offsets` end near `u64::MAX`, a GGUF offset near it, or a shape whose byte count overflows passed the check in release builds. All are now checked arithmetic. A GGUF file end to end is tested since Llama 3.2: `rope_freqs` became llama3 rope scaling (unit test `rope_freqs_become_llama3_scaling`), checked against llama.cpp (guides/models.md).
> * Item 14, rest: `tests/tiny.rs` generates checkpoints (no download) and checks FP8 (per-tensor, per-channel, block), int4 (compressed-tensors sym/asym, AWQ) dequantization against values computed while writing, the GPU against the CPU reference for those formats, the fp8 KV cache, submission splitting, llama3 rope, Mistral's window limit, and a GGUF file (F32/F16/BF16/Q8_0, permuted q/k) against its safetensors twin; `too_many_state_slots_are_refused` covers the recurrent-state refusal. Writing it found two load bugs, fixed: the logits buffers were sized `max_seqs * vocab` (99 GB for 100,000 sequences of Qwen3.5, a raw Vulkan error instead of the refusal; now `min(max_seqs, max_batch_tokens)` rows), and an oversized workspace was allocated into system memory by RADV (it OOM-killed desktop programs on lorien); each workspace buffer is now checked against the room left first.
> * MoE experts and tiled order: `moe_experts_in_every_format_match_the_reference` (bf16, FP8 block/channel, int4 sym/asym, AWQ), `moe_gguf_experts_match_their_twin` (stacked GGUF experts) and `tiled_value_heads_are_a_permutation` (Qwen3.5 tiled value heads). Planted bugs (one int4/GGUF expert weight in 8 scaled; the tiled flag ignored on the GPU) fail them. A router near-tie flips an expert choice in about one prompt in 30 of these tiny models (any format); the MoE tests allow one such prompt out of 8.
> * Still open: nothing.

Scope: `crates/bellows-model` (version 0.1.0), documented in `docs/crates/bellows-model/` (17 pages). Checked against the source on 2026-12-04; `cargo test --release -p bellows-model` passes on lorien (4 unit + 13 integration tests, all four test models present in the HF cache, GPU present). No real model was loaded beyond what the tests load; no `bellows` command other than `serve --help` was run.

There were no old pages for this crate (the `docs/crates/` directory only had `index.md`), so list 1 covers stale statements in the code's doc comments, messages and the other docs that mention the crate.

## 1. Stale or wrong statements

1. `src/lib.rs:1-10` (crate doc): `dense::DenseModel` is "Llama-family decoder (Qwen3 today) on the GPU, one sequence with a contiguous KV cache. M1 replaces the cache with paged blocks shared by a batch." The code runs batches over a paged KV cache and covers Qwen2/Qwen3/Qwen3-MoE/Qwen3.5/Llama/Mistral. The list of modules omits `gguf`, `gguf_model` and `vision`.
2. `src/lib.rs:52-54` (`resolve` doc): "a directory with `config.json`, or a Hub id". It also accepts a path to a `.gguf` file (checked first, `lib.rs:57`).
3. `src/dense.rs:1-2` (module doc): "Qwen3 now; Llama/Mistral without biases share it". Biases are supported on every linear (`Checkpoint::bias_of`, `dense.rs:455`), and Qwen2, Qwen3.5 and Qwen3-MoE run too.
4. `src/dense.rs:153-155`: the doc line "A linear layer's weight on the device, in its checkpoint's format." sits on `const SUBMIT_ROWS` (followed by the constant's own doc line) instead of on `struct Weight` (`dense.rs:157`), which has no doc of its own.
5. `src/safetensors.rs:1` (module doc): only `.safetensors` checkpoints; `Checkpoint::open` also opens GGUF files (`safetensors.rs:210`).
6. `src/safetensors.rs:339`: error text `"{name}: {dtype:?} weights (quantization arrives in M3)"`. M3 (FP8, int4) is done; the message is shown for integer or float8 tensors read through `bf16`.
7. `src/safetensors.rs:238`: `Checkpoint::file_bytes` is "an upper bound on its weights' device memory". Not true for GGUF: quantized blocks are padded to 4-byte slots (Q8_0 34 -> 36, Q6_K 210 -> 212, IQ3_XXS 98 -> 100, IQ2_XXS 66 -> 68, Q4_0/IQ4_NL 18 -> 20, Q5_0 22 -> 24 bytes) and a quantized `token_embd.weight` is uploaded as bf16 (`dense.rs:540`, via `Checkpoint::bf16`); the project's notes give 2.5 GB for the 27B's embedding.
8. `src/encoder.rs:96-103` (`is_encoder`) says `true` for `model_type` `bert`, which `EncoderConfig::from_json` (`encoder.rs:56`) refuses. The binary uses `is_encoder` to pick the loader (`crates/bellows/src/main.rs:603`), so a BERT model gets the encoder's refusal message, which is acceptable but the two lists disagree.
9. `docs/crates/index.md` (crate table): bellows-model "Depends on `bellows-kernels`, `bellows-tokenizer`, `quench-image`". `quench-image` is a dev-dependency only; the normal dependencies are bellows-core, bellows-kernels, bellows-tokenizer, bellows-vk and quench-serde (`Cargo.toml`). Not changed (outside this crate's directory).
10. `docs/plan.md` (GGUF section) says "every block type decodes as gguf-py (CPU) and the GPU kernels match the CPU dequantization". `tests/data/gguf_blocks.json` has 11 types and no `IQ4_NL` entry; `tests/gguf.rs:76` asserts 11 x 6 x 2 combinations. `IQ4_NL` is decoded (`gguf.rs:227`) but untested. (plan.md not edited: author document.)
11. `docs/plan.md` names a verified file "Qwen3.8-27B IQ3_S" while `GgmlType::from_id` refuses tensor type `IQ3_S` (id 21, `gguf.rs:66`) and `Gguf::open` refuses any file containing one. The same paragraph says the 27B runs an IQ3_XXS matvec, so the file's name is probably that of the quant mix and the file holds no `IQ3_S` tensors. Not verified (the file was not opened). The book quotes the plan's wording.
12. The task brief lists `quench-image` among the dependencies; it is a dev-dependency only.

## 2. Exists in the code but was undocumented

Public items without a doc comment (all now documented in the book):

* `lib.rs:24` `Error` (and its variants), `lib.rs:50` `Result`.
* `config.rs:89` `LinearAttention::value_dim`, `config.rs:128` `ModelConfig::from_dir`, `config.rs:138` `ModelConfig::from_json`; most `ModelConfig` fields (8 of 24 have doc comments).
* `dense.rs:358` `DenseModel`, `dense.rs:702` `block_size`, `dense.rs:711` `vocab_size`.
* `encoder.rs:44` `EncoderConfig::from_dir`, `:50` `from_json`, `:86` `head_dim`, `:195` `EncoderModel`, `:336` `num_blocks`, `:340` `block_size`, `:576` `ReferenceEncoder::load`.
* `gguf.rs:49` `GgmlType::from_id`, `:340-369` the five `MetaValue::as_*`, `:395` `GgufTensor::elements`, `:548` `Gguf::arch`, `:557` `Gguf::file_bytes`.
* `reference.rs:90` `ReferenceModel`, `:113` `ReferenceModel::load`.
* `safetensors.rs:16` `TensorInfo`, `:28` `len_bytes`, `:32` `elements`, `:295` `Checkpoint::info`, `:299` `has`, `:309` `names`.
* `vision.rs:486` `VisionTower::load`, `:669` `ReferenceVision::load`, `:698` `ReferenceVision::encode`; most `VisionConfig` fields.

Behaviour not written down anywhere before:

* The memory model: `device_room` (`dense.rs:67-90`), `check_weights_fit` (`dense.rs:1161`), the recurrent-state refusal with its `--max-num-seqs` advice (`dense.rs:603-632`), the KV pool bound by `max_storage_buffer_range` (`dense.rs:649`), the workspace sizes (`dense.rs:562-601`).
* Multi-part (mixed GGUF type) weights and `matmul_strided` (`dense.rs:157-212`).
* Every error message and batch rule (`DenseModel::check`, `EncoderModel::sequences`).
* Which `config.json` keys are read and which are ignored (`sliding_window`, `hidden_act`, `quantization_config`, ...).
* The test environment variables `BELLOWS_SKIP_GPU`, `BELLOWS_TEST_MODEL`, `BELLOWS_TEST_ENCODER` (only in test-file comments), and that tests whose model is missing pass silently.
* `examples/preprocess.rs` (writes `<out>.rgba` and `<out>.patches`).
* The fixtures' origin: the scripts that produced `gguf_blocks.json`, the two logits files and `qwen35_vision.json` are not in the repository (`scripts/` holds only `shaders.sh` and `unicode_tables.py`).

## 3. Open questions and suspected bugs

1. **GGUF MoE with mixed gate/up types runs only the first part** (`dense.rs:1074-1078` with `dense.rs:243-246`, `safetensors.rs:110-122`). The expert list is `[gate 0, up 0, gate 1, up 1, ...]` (`dense.rs:479-480`); when `ffn_gate_exps` and `ffn_up_exps` have different GGUF types, `Linear::stack_runs` returns `2 * experts` single-tensor runs and `Weight::upload_runs` a weight with that many parts. The MoE path calls `Weight::get()`, which only `debug_assert!`s a single part; a release build passes the first part (expert 0's gate) to `moe_matmul` as if it were the whole stacked matrix: wrong results or reads past the buffer. Safetensors and same-type GGUF files are unaffected. A load-time refusal (or per-part MoE matmuls) would fix it.
2. **FP8 block size derived from the scale grid** (`safetensors.rs:400-402`): `(bn, bk) = (ceil(n / gn), ceil(k / gk))`. For a dimension that is not a multiple of the real block (128), e.g. `n = 300` with 128-row blocks (`gn = 3`), this gives `bn = 100`, passes the count check (`safetensors.rs:406`) and dequantizes rows 100..127 with the wrong scale. `quantization_config.weight_block_size` is not read. No such checkpoint was tried.
3. **`EncoderModel::forward` panics on a long block table** (`encoder.rs:409-412`): `tables[s * mbs..][..t.len()]` with `t.len() > max_blocks_per_seq` panics; `sequences()` (`encoder.rs:356-394`) does not check the table length (the decoder does, `dense.rs:777`). `EncoderModel::load` also does not check for zero options (`block_size = 0` divides by zero at `encoder.rs:272`).
4. **The CPU reference ignores tiled value heads** (`reference.rs:321-327`: `kh = vh / ratio`). For a GGUF Qwen3.5 file with more value than key heads (`bellows_v_heads_tiled`), `ReferenceModel` maps value heads to the wrong key heads, so it cannot serve as the check for GGUF hybrids (the GPU path handles `tiled`, `dense.rs:1044`).
5. **Memory checks that can be bypassed**: `kv_blocks: Some(n)` (`--num-gpu-blocks-override`) skips both the room and the `max_storage_buffer_range` bound (`dense.rs:645-652`); the encoder sizes its pool without a room check and only calls `device_room` after allocating (`encoder.rs:274, 332`); weight uploads are only guarded by the file-size estimate (item 1.7), so a GGUF model can allocate past the reserve during upload before the later checks fail. `VisionTower::encode` allocates per image at request time (`vision.rs:550-573`) with no check, although the project's notes say requests never allocate.
6. **Mistral `sliding_window` is ignored** (`config.rs`, not read): a Mistral checkpoint with a sliding window attends over the full context, which differs from the reference implementation beyond the window. Qwen2's `use_sliding_window` is likewise ignored (off in released configs). `hidden_act` of decoders is not checked (SiLU assumed).
7. **GPTQ checkpoints get a misleading error**: a GPTQ layer has `<prefix>.qweight` and takes the AWQ path (`safetensors.rs:366-367`); the shape check fails with `"{prefix}: AWQ shapes ..."` (`safetensors.rs:484-485`) instead of saying GPTQ is unsupported.
8. **`mrope_section` with non-integer entries panics** (`config.rs:188-192`): `a.len() == 3` is checked before `filter_map(Value::as_u64)`, then `s[0..2]` is indexed.
9. **`nextn_predict_layers > block_count` underflows** (`gguf_model.rs:56`, u64 subtraction): panic in debug, a huge layer count in release. Only for a malformed file.
10. **Misleading GGUF error** for arrays nested deeper than 4 levels: `"{path}: metadata type 9"` (`gguf.rs:463, 474`).
11. `VisionConfig::from_dir` treats any read error of `config.json` (not only "not found") as "no vision tower" (`vision.rs:60-63`).
12. `EncoderConfig::max_len` underflows when `pad_token_id + 1 > max_position_embeddings` (`encoder.rs:92`); `positions_with_type` panics if the token-type table is shorter than `hidden` (`encoder.rs:152`). Malformed configs only.
13. Tests whose model is not in the HF cache return early and pass (`tests/*.rs` `model_dir()`), so a CI run without models is green without exercising the GPU model paths. Consider printing a skip notice or an env var that makes missing models fail.
14. Not covered by tests: `IQ4_NL`, GGUF float tensors, a GGUF file end to end (`Gguf::open`, `config_json`, `tensor_map`, transforms), float8 and int4 checkpoints, safetensors header validation, `resolve`, the fp8 KV cache, Llama/Mistral/Qwen2, the recurrent-state refusal, submission splitting.
15. `Error` is not `Clone`/`PartialEq` and carries free-text messages only; callers (engine, server) match on variants. Whether `Error` is `Send + Sync` depends on `bellows_vk::Error` (not checked).
16. *Unverified* in the book: the examples written from the code (marked in `usage.md` and `api-config.md`), the Bielik checkpoints' `model_type`, and peak host memory during load.
