# Gap report: bellows-kernels

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * Section 1: the crate doc, `MatmulKind::Auto`, `conv1d` `info`, `MOE_MAX_TOP_K` and `attention_scratch_bytes` doc comments corrected; the `docs/crates/index.md` row names `bellows-vk` only. The `Flash` doc's missing `subgroup_size >= 16` is moot: item 5.
> * Items 1-4: `hq == 0` is a bad shape; zero fp8 blocks / int4 groups in `moe_matmul` are refused; `attention_plan(.., Some(0))` maps every row; a bidirectional key count of 0 runs no tile (`kb < last + 1`, SPIR-V regenerated).
> * Items 5-6: `Kernels::new` refuses subgroup sizes other than 32 and 64 instead of computing wrong results.
> * Item 7 (part): KV pools (paged, flash, `qkv_rope_store*`, `kv_store`) and the embedding table are size-checked. Still unchecked: rope table, `tables` beyond one row, `gather_rows` `x`, conv/delta state buffers, `moe_combine` `weights`, `moe_matmul` `lists`/`counts`, index values (listed on the internals page).
> * Item 8: `kv_store` takes a `KvFormat` and refuses `Fp8`.
> * Item 9: `moe_route` zeroes only `experts` words of `counts`.
> * Item 11: documented on the testing page (shaderc version; no `spirv-val` in the test).
> * Item 13: IQ4_NL is in the GGUF fixture (`scripts/gguf_fixture_iq4nl.py`, gguf-py values) and the GPU test; the `Coop` pass runs only where the device has cooperative matrices.
> * Tests: `launchers_reject_bad_sizes` covers the new refusals.
> * Item 7 (rest): rope tables, block tables, `gather_rows` `x`, conv and delta state must be whole units; `conv1d` `positions`, `conv_state` `x`/stride, the small `gated_delta` buffers, `moe_combine` `weights`, `moe_matmul` `lists`/`counts`/`top_k`/`cap` are checked. Index values stay unchecked (they are in GPU memory; documented).
> * Item 10: `MatmulKind::Auto` is resolved into a private `Path` before dispatch, so no arm handles it twice; the coop "no build fits" guard is kept as a defensive error (commented).
> * Item 14: `matmul_strided` has a test here (`matmul_strided_writes_column_ranges`); the testing page maps every other kernel to the bellows-model test that runs it. The MoE matvec for FP8/int4/GGUF experts and the tiled value-head order are now tested too, in bellows-model's `tests/tiny.rs` (generated checkpoints; planted bugs fail them).
> * Item 15: documented on the internals page (rows in y/z above the device limit are refused by `Recorder::dispatch`).
> * Item 12: by design (`BELLOWS_SKIP_GPU`), documented.

Scope: `crates/bellows-kernels` (src, glsl, spv, tests, examples), `scripts/shaders.sh`, and the GGUF GPU test in `crates/bellows-model/tests/gguf.rs` where it covers this crate. There were no earlier pages for this crate; "old docs" below are the doc comments, shader comments, `docs/crates/index.md` and the workspace `README.md`. Tests run: `cargo test --release -p bellows-kernels` on lorien: 13 passed (65 s), including `spv_matches_sources` (glslc present).

## 1. Stale or wrong statements

* `src/lib.rs:5-6` (crate doc): "Activations are f32; weights are bf16 packed two per `u32`." Weights are also fp8 e4m3 with block scales, int4 with group scale/zero, and 12 GGUF block types (`WeightFormat`, lib.rs:153-167).
* `src/lib.rs:241-243` (`MatmulKind::Auto` doc): "matvec for up to 8 rows, else the GEMM if the device has cooperative matrices, else matvec in blocks of 8 rows." The code (lib.rs:906-912) first sends `k % 8 != 0` to `Basic`, and takes the GEMM only when `k % 32 == 0`.
* `docs/crates/index.md` (table row): bellows-kernels "Depends on `bellows-vk`, `bellows-core`". `bellows-core` is only a dev-dependency (`Cargo.toml` `[dev-dependencies]`).
* `src/lib.rs:471-473` (`conv1d` doc): `info [rows, 3]` = "(state slot, first row of the sequence in the batch, its position)". The third value is the *sequence's first position in the batch* (`p0`, conv1d.comp:6, 24); the row's own position comes from the separate `positions` buffer.
* `src/lib.rs:1254-1256`: one doc comment ("Most experts and most experts per token the routing kernel takes.") sits on `MOE_MAX_EXPERTS` only; `MOE_MAX_TOP_K` has none.
* `src/lib.rs:1349-1350` (`Flash` doc): "none without cooperative matrices or when the shared memory does not fit" omits the `subgroup_size >= 16` condition (lib.rs:1368).
* `src/lib.rs:1433-1435` (`attention_scratch_bytes` doc): "workgroups (rows * kv heads)". Workgroups are `hkv * ceil((hq / hkv) / 8) * listed rows` (lib.rs:1006-1007); the bound still holds.
* Task brief / expectations, not code: `CoopShape` and `gguf_layout` are **private** (lib.rs:112, 201), not part of the API.

## 2. Exists in the code, was undocumented

* No doc comments on: `WeightRef::data`, `WeightRef::format`, `MoeShape::experts`, `MoeShape::top_k`, `DeltaShape::{k_heads, v_heads, z_off, b_off, a_off, eps}`, `AttentionShape::{rows, hq, hkv, dim, scale}`, `MOE_MAX_TOP_K`, `KvFormat::bytes` (has one), `SPIRV` (has one). Documented in api-*.md.
* All `Error::Usage` texts and which conditions produce them (now tabled per launcher).
* Which bindings each launcher does **not** size-check (now listed in internals.md).
* Push-constant layouts, grids, workgroup sizes and specialization constants of all 34 shaders (now in shaders.md).
* The i-quant tables buffer layout (784 words) was only in `weights.glsl` comments and `gguf_table_words`.
* GGUF slot padding (`GGUF_TYPES` slot sizes vs ggml block sizes) and that `bellows_model::gguf::GgmlType::to_slots` produces it.
* Pipeline names used in GPU profiles; GGUF GEMM builds are named `matmul_coop_gguf{ty}_0/_1/_2` while the others are `_strip/_stack/_block` (lib.rs:784).
* `Recorder` inserts a full barrier after every command (bellows-vk), so launches need no manual barriers.
* `examples/subgroup_size.rs` needs a `sgsize.spv` that is not in the repository.

## 3. Open questions and suspected bugs

1. **Panic instead of `Err` in `paged_attention` with `hq == 0`** (lib.rs:988, 1006-1012): `hq.is_multiple_of(hkv)` is true for 0, `gblocks = 0`, `workgroups = 0`, then `ATTENTION_TARGET_WORKGROUPS.div_ceil(0)` panics.
2. **Panic in `moe_matmul` with `Fp8 { bk: 0, .. }` or `Int4 { group: 0 }`** (lib.rs:591, 597, 607): `0.is_multiple_of(8)` is true, so the checks pass and `k.div_ceil(0)` panics. `matmul_core` rejects these (`bn > 0 && bk > 0`, `group > 0`; lib.rs:861, 867). Also `Fp8 { bn: 0 }` with `n == 0` reaches `en.div_ceil(0)` (lib.rs:613).
3. **`attention_plan(rows, Some(0))` panics** in `step_by(0)` (lib.rs:1412).
4. **Bidirectional flash attention with a key count of 0** (flash_attention.glsl:88): `last = pos0 - 1` underflows to `u32::MAX`, and the key loop (`for kb = 0; kb <= last`) runs ~2^27 tiles: likely a device timeout. Not checked by the launcher (lib.rs:1102-1128).
5. **Subgroup-size assumptions in `paged_attention.glsl`** (lines 23-27, 68, 73): at most `MAXE = 4` words per lane and `MAXSG = 4` subgroups per 128-thread workgroup. With 16-lane subgroups (some Intel/other drivers), a 256-dim f16 head (`words = 128`, `ne = 8`) silently ignores half the head, and the 8 subgroups index `s_m[MAXV]`/`s_acc` past their size. The launcher (lib.rs:988) checks only `dim <= 256`. Correct for 32- and 64-lane subgroups (AMD, NVIDIA).
6. **GEMM subgroup count** (lib.rs:131): `clamp(256 / subgroup_size, 2, 16)` differs from the real subgroup count for subgroup sizes below 16 or above 128; `matmul_coop.glsl:86-88` then maps subgroups outside the `SGM x SGN` grid. Exotic, but unchecked.
7. **Weak or missing size checks** (GPU reads/writes out of range instead of an error): `tables` checked for one row only (lib.rs:995, 1122); KV pools never (paged, flash, qkv_rope_store, kv_store); `embed` table (lib.rs:441-445); `rope` table; `gather_rows` `x`; `conv1d` `state`/`positions`; `conv_state` `x`/`state` and `stride >= channels` (lib.rs:505); 7 of 8 `gated_delta` buffers (lib.rs:528); `moe_combine` `weights`; `moe_matmul` `lists`/`counts` and `top_k <= experts`. Index values are never range-checked.
8. **`kv_store` on an fp8 pool** (lib.rs:1203-1217): it always writes f16 pairs and takes no `KvFormat`, so using it with an fp8 cache silently corrupts it. Only the doc comment says "f16 caches only".
9. `moe_route` fills the **whole** `counts` slice with 0 (lib.rs:557), not just `experts` words; harmless if callers pass an exact slice.
10. Unreachable branches: `matmul_coop: no build fits` (lib.rs:932-935; the block build accepts any `m` with `k % 32 == 0`) and `MatmulKind::Auto` in the `Basic | Auto` arm (lib.rs:939).
11. **`spv_matches_sources`** (tests/kernels.rs:45-65): byte equality depends on the exact shaderc version (a different `glslc` may emit different but valid SPIR-V and fail the test); it does not run `spirv-val` (the script does); it is skipped silently without `glslc`.
12. `gpu()` in tests/kernels.rs:13-21 panics when no Vulkan device exists unless `BELLOWS_SKIP_GPU` is set (consistent with README.md:65, "GPU tests need a Vulkan device; BELLOWS_SKIP_GPU=1 skips them"); CI without a GPU must set it.
13. **IQ4_NL (type 20) has no GPU test**: `GGUF_TYPES` lists 12 types, but `bellows-model/tests/data/gguf_blocks.json` has 11 (no IQ4_NL) and `gpu_kernels_decode_every_type` asserts `11 * 6 * 2` (bellows-model/tests/gguf.rs:95). That test also runs `MatmulKind::Coop` unconditionally, so it fails on devices without cooperative matrices.
14. Not covered by any test in this crate: GGUF, `conv1d`, `conv_state`, `gated_delta`, `moe_route`, `moe_matmul`, `moe_combine`, `gate_mul`, `gelu_tanh`, `rmsnorm_offset`, `matmul_strided`, `qkv_rope_store_with` with `rot < dim`. Whether bellows-model tests cover them was not checked.
15. Kernels with rows (or sequences, heads) in grid y/z (`embed`, `silu_mul`, `gate_mul`, `gather_rows`, `kv_store`, `conv1d`, `moe_combine`, `rope`, `qkv_rope_store`, attention) fail in `Recorder::dispatch` above the device's y/z workgroup limit (65535 on most devices); only norms, activations and matmul column blocks are spread. Acceptable for current batch sizes; undocumented before.
