# Gap report: bellows-core

> **Fixed 2026-12-04** (the pages of the book describe the fixed behaviour; the text below is the original finding):
> * The `Cargo.toml` description, the README and `plan.md` no longer mention host tensors.
> * Item 1: `matmul_t` returns an empty vector for `m == 0` (and `n == 0`).
> * Item 2: `max_abs_diff` counts a NaN on one side as an infinite difference (both NaN, or equal infinities: 0).
> * Item 3: `argmax` passes over NaN anywhere (0 for an empty or all-NaN slice, as documented).
> * Item 4: `rmsnorm`, `layernorm`, `rope` and `attention`/`attention_bidirectional` assert their shapes (whole rows, weight lengths, `hq` a multiple of `hkv > 0`, `k`/`v` lengths).
> * Item 6: `cosine` asserts equal lengths.
> * Item 5 needs no change: the tolerance (2.2e-16) is far below the smallest e4m3 step (2^-9), and `f8e4m3_round_trip` checks ties to even. Item 7: by design: the weight is taken as given, and the caller adds the 1. Qwen3.5 stores its norm weights that way: bellows-model's `norm_plus_one` makes the reference model add 1 before `rmsnorm` and passes a 1.0 offset to the GPU norm kernels; the GGUF loader undoes llama.cpp's stored `+1`. Stated on the function. Nothing is still open.
> * Tests: `nan_and_empty_inputs`, `rmsnorm_refuses_a_partial_row`, `attention_refuses_mismatched_heads` (13 tests).

Written against the source of 2026-12-04 (`crates/bellows-core`, version 0.1.0). Pages: `docs/crates/bellows-core/` (index, usage, api, api-ops, internals, testing). `cargo test -p bellows-core` was run (10 passed). Every snippet in the pages was compiled and run in a scratch crate outside the repository; the values quoted (including the edge cases below) come from those runs.

There were no earlier book pages for this crate. "Old docs" below are the crate's own doc comments and manifest, `README.md` and `docs/plan.md`.

## 1. Stale or wrong statements found

* **`Cargo.toml` description** "dtypes, host tensors and CPU reference ops" and **`docs/plan.md`** ("bellows-core: dtypes (bf16/f16/fp8), host tensors, CPU reference ops"): there is no host tensor type; ops take bare `&[f32]` slices with explicit dimensions.
* **`README.md:50`**: "dtypes (bf16/f16), CPU reference ops". The crate also converts float8 e4m3 (`f8e4m3_to_f32`, `f32_to_f8e4m3`) and has byte helpers.
* **`src/lib.rs:1`** "Dtypes, byte conversions and CPU reference ops": accurate.
* **`src/lib.rs:3-5`**: "checked by hand-computed tests". Partly: `rope_scaling_matches_hf` checks against numbers from HF transformers, and several ops have no test at all (see section 2 and the testing page).

## 2. In the code but undocumented (now covered)

* `dtype::to_f32` is not re-exported at the crate root (`src/lib.rs:10`), unlike the scalar conversions.
* Several public functions have no doc comment: `DType::size`, `bf16_to_f32`, `f16_to_f32`, `ops::softmax`, `ops::silu`, `ops::add_in_place`, `ops::cosine` (`dtype.rs:57`, `67`, `81`; `ops.rs:234`, `241`, `252`, `279`). Their behaviour is now in the API pages.
* The NaN and overflow behaviour of every conversion: `f32_to_bf16` sets the quiet bit `0x40`; `f16_to_f32` canonicalises NaN to `0x7fc0_0000`; `f32_to_f16` returns `0x7e00` for NaN and infinity from 65520 up; `f32_to_f8e4m3` maps infinity to `0x7e`, `-0.0` to `0x80`, any NaN to `0x7f`.
* `to_f32` and `bytes_f32` drop a trailing partial element silently.
* `RopeScaling` semantics in full (correction range, truncation, the `+0.001` guard, the f32 rounding of frequencies), and `yarn_attention_factor`'s DeepSeek branch.
* Edge cases: `argmax(&[])` returns 0; `softmax` of all `-inf` is all NaN; `cosine` with a zero vector is NaN; `max_abs_diff` ignores NaN differences; `add_in_place` and `layernorm` truncate to the shorter slice through `zip`.
* `matmul_t` threading model (scoped threads, `available_parallelism`, fallback 4) and its determinism.

## 3. Open questions and suspected bugs

1. **`ops::matmul_t` panics for `m == 0`** (`src/ops.rs:16`): `out_t.chunks_mut(chunk * m)` with `m == 0` panics with "chunk size must be non-zero" (reproduced). An empty batch is a plausible input; returning an empty vector would be consistent with `n == 0`, which works.
2. **`ops::max_abs_diff` hides NaN** (`src/ops.rs:289`): `fold(0.0, f32::max)` drops NaN, so a kernel that writes NaN everywhere compares as `0.0` difference against any reference. Since this function is the oracle for kernel tests, a NaN-producing kernel can pass. Suggest treating NaN as infinite difference, or documenting that callers must check finiteness.
3. **`ops::argmax` with NaN at index 0** (`src/ops.rs:259-267`) returns 0 whatever follows (`*v > NaN` is always false). With empty input it returns 0 rather than signalling. bellows-engine's sampler uses it for greedy decoding (`crates/bellows-engine/src/sampler.rs:108`, `:133`), and the model tests compare GPU and CPU with it; a NaN logit at token 0 would pin the output to token 0.
4. **No shape validation in most ops**: `rmsnorm` (`ops.rs:38`) accepts a trailing partial row and normalises it with the full `dim` as divisor; `layernorm` (`ops.rs:293`) has no length checks at all (short `w`/`b` silently shorten output rows); `attention` (`ops.rs:166`) does not check `hq % hkv == 0` (a non-multiple silently maps heads wrongly or panics on an index, `hkv == 0` divides by zero); `rope` (`ops.rs:147`) does not check `x.len()`. For a reference implementation, `assert_eq!`s like those in `matmul_t` would catch caller mistakes early.
5. **`f32_to_f8e4m3` tie detection uses `f64::EPSILON` as an absolute tolerance** (`src/dtype.rs:124`). For the magnitudes involved (mantissa steps of 1/8 scaled to integers up to 8) this is exact enough, and the exhaustive round-trip test passes; noted because a value within 2.2e-16 of a tie but not on it would be rounded as a tie. Inputs are `f32`, so such values cannot occur after scaling: probably not a real bug.
6. **`cosine` uses different lengths for the dot product and the norms** (`src/ops.rs:279-284`): the dot product runs over the shorter slice (`zip`), the norms over each full slice. Mismatched lengths give a wrong number instead of a panic.
7. *Could not determine*: whether `rmsnorm` is meant to cover models whose norm weight is stored as `w - 1` (Gemma style, `out * (1 + w)`). The function multiplies by `w` as is; whether callers add 1 before calling was not checked for this report.
