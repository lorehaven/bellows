---
title: Testing
parent: bellows-core
grand_parent: Crates
nav_order: 5
---

## The crate's own tests

* One integration test file, `crates/bellows-core/tests/ops.rs`, with the default libtest harness. No unit tests in `src/`, no doc tests, no fixtures. Run with:

```bash
cargo test -p bellows-core
```

Result at the time of writing: 13 tests, all passing, in under 0.01 s. No GPU and no network are needed.

| Test | What it checks |
|---|---|
| `bf16_round_trip_and_rounding` | exact bf16 values round-trip; `1 + 2⁻⁸` (a tie) rounds to 1.0; NaN stays NaN |
| `f16_values` | `f16_to_f32` of 1.0, −2.0, 65504, the smallest subnormal and infinity; `to_f32(DType::F16, ..)` |
| `matmul_matches_hand_computation` | a 2×3 by 2×3 `matmul_t` against hand-computed numbers |
| `rmsnorm_unit_rows` | one row against the formula |
| `rope_at_position_zero_is_identity_and_preserves_norm` | position 0 changes nothing; position 3 keeps the vector's length |
| `attention_single_key_returns_value` | one query at position 0 returns `v[0]` |
| `small_helpers` | `argmax` ties, `l2_normalize`, `cosine`, `softmax`, `silu_mul` |
| `f16_rounding` | `f32_to_f16` round trips, ties to even, overflow to infinity, 0.1 within 1e-4 |
| `rope_scaling_matches_hf` | YaRN and Llama 3.1 inverse frequencies against numbers from HF transformers' `modeling_rope_utils` (float32), dim 128, theta 1e6; the YaRN table's cos at position 0 equals the attention factor |
| `nan_and_empty_inputs` | `argmax` passes over NaN (also at index 0) and returns 0 for all-NaN or empty input; `max_abs_diff` treats one-sided NaN as infinite, matching NaN and equal infinities as 0; `matmul_t` with `m = 0` or `n = 0` is empty |
| `rmsnorm_refuses_a_partial_row` | `rmsnorm` panics on input that is not whole rows (`should_panic`) |
| `attention_refuses_mismatched_heads` | `attention` panics when `hq` is not a multiple of `hkv` (`should_panic`) |
| `f8e4m3_round_trip` | all 256 e4m3 patterns round-trip (NaN patterns stay NaN), saturation at ±448, ties to even |

Not covered by tests: `layernorm`, `gelu`, `gelu_tanh`, `erf`, `attention_bidirectional`, `rope_table` with `RopeScaling::Linear`, `RopeScaling::yarn_attention_factor` with both mscales, `add_in_place`, `u32_bytes`, `bytes_f32` with a partial trailing group, and the `m == 0` / NaN edge cases listed in the [API](api-ops.md).

## Testing code built on the crate

The crate is itself the test oracle for GPU kernels. The pattern used across [bellows-kernels](../bellows-kernels/index.md):

1. Generate deterministic inputs on the CPU.
2. Upload them with [bellows-vk](../bellows-vk/index.md), run the kernel, download the result.
3. Compute the same thing with `bellows_core::ops` and compare with `ops::max_abs_diff` (or `ops::cosine` for embeddings) against a tolerance chosen for the kernel's precision (f16 or fp8 storage needs a wider one).

```rust
use bellows_core::ops;

fn assert_close(got: &[f32], want: &[f32], tol: f32) {
    let diff = ops::max_abs_diff(got, want);   // panics on a length mismatch
    assert!(diff <= tol, "max abs diff {diff} > {tol}");
}
```

`max_abs_diff` counts a NaN on one side as an infinite difference (see its API entry), so a kernel that writes NaN fails the tolerance check by itself.
