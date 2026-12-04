---
title: Weight formats
parent: bellows-kernels
grand_parent: Crates
nav_order: 8
---

Byte-exact layouts of the weight and KV formats the kernels read, as decoded in `glsl/weights.glsl` and `glsl/common.glsl`. All multi-byte values are little-endian. A weight matrix is `[n, k]` (row `n` = output column); `j` counts groups of 8 weights along `k` (`k = 8j .. 8j + 7`), the unit every kernel loads.

## bf16 (`WeightFormat::Bf16`, `W_BF16`)

Two bf16 per u32, element `2i` in the low 16 bits: `bf16_lo(u) = uintBitsToFloat(u << 16)`, `bf16_hi(u) = uintBitsToFloat(u & 0xffff0000)`. Row `n` starts at u32 `n * k / 2`; the kernels load one `uvec4` (8 weights) at index `n * (k / 8) + j`. No scales. Size `n * k * 2` bytes. Norm weights (`rmsnorm`, `qkv_rope_store`) and the embedding table use the same packing.

## float8 e4m3 (`WeightFormat::Fp8 { bn, bk }`, `W_FP8`)

Four e4m3 ("fn": no infinities, max 448) bytes per u32, byte `i` = element `4j + i`; one `uvec2` (8 weights) at `n * (k / 8) + j`.

Decoding (`fp8x4`): the 7 magnitude bits of each byte are placed at f16 bits 13..7 and the sign at bit 15; that f16 has the same mantissa and an exponent bias of 15 instead of 7 (subnormals included), so the value is the f16 times 2^8. The result is exact.

Scales: f32 `wscale[(n / bn) * kblocks + (8j) / bk]`, `kblocks = ceil(k / bk)`; a weight is `fp8 * scale`. Per tensor `bn = n, bk = k` (one scale), per output channel `bn = 1, bk = k`, DeepSeek/Qwen-style blocks `bn = bk = 128`. `bk % 8 == 0` so a group of 8 never straddles two scale blocks.

When the scale is constant along `k` (per tensor, or per channel: `bk >= k` and `bn == 1` or `bn >= n`), the matvec and the f16 GEMM do not scale each weight: they decode without the 2^8 (`fp8x4_raw`, or the f16 bits of `fp8x4_half` staged as they are) and multiply each output once by `256 * scale` (`fp8_late_scale`, `fp8_column_scale`). The same weights can also go, unconverted, to the float8 matrix units on RDNA4 with quantized activations ([the float8 path](api-matmul.md#the-float8-path-fp8-weights-on-rdna4)). Block scales vary along `k` and keep the per-weight decode.

## Unsigned int4 (`WeightFormat::Int4 { group }`, `W_INT4`)

Eight 4-bit values per u32 along `k`: weight `k = 8j + i` is bits `4i .. 4i + 3` of u32 `n * (k / 8) + j`. Size `n * k / 2` bytes.

Scale/zero: one u32 per row and group of `group` along `k`, at `n * kblocks + (8j) / group`, holding `packHalf2x16(scale, zero)` (scale in the low half, zero in the high half, both f16). A weight is `(q - zero) * scale`. `group % 8 == 0`. GPTQ / compressed-tensors and AWQ checkpoints are repacked into this layout by [bellows-model](../bellows-model/index.md).

## GGUF blocks (`WeightFormat::Gguf { ty }`, `W_GGUF`)

Each row of `k` weights is `k / QK` ggml blocks of type `ty`. On the GPU every block occupies a **slot**: the file's block bytes followed by zero padding up to a multiple of 4 bytes (`SLOT` words), so every field is read as aligned u32 words. Block `b` of row `n` starts at word `(n * (k / QK) + b) * SLOT`. `bellows_model::gguf::GgmlType::to_slots` makes the copy.

The ggml type id is a specialization constant (`GGML_TYPE`, default 8), so each type is its own pipeline; `QK` and `SLOT` are derived from it at pipeline creation. `wload(n, j)` calls `gguf_load(base, e)` with `e = 8j % QK`, which fetches the 4 words that hold the quants of weights `e .. e + 7` (for Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL it returns zeros: those load inside the decoder); `wdecode` calls `gguf_decode`, which reads the block's scales itself (neighbouring threads share them) and produces the 8 floats.

Offsets below are bytes within the block. `d`, `dmin`, `m` are f16. `q` is the quant.

| id | Type | QK | Block / slot bytes | Layout | Weight `i` of the block |
|---|---|---|---|---|---|
| 2 | Q4_0 | 32 | 18 / 20 | `d` @0, `qs[16]` @2 | `q` = low nibble of `qs[i]` for `i < 16`, high nibble of `qs[i - 16]` otherwise; `(q - 8) * d` |
| 3 | Q4_1 | 32 | 20 / 20 | `d` @0, `m` @2, `qs[16]` @4 | as Q4_0; `q * d + m` |
| 6 | Q5_0 | 32 | 22 / 24 | `d` @0, `qh` u32 @2, `qs[16]` @6 | low 4 bits as Q4_0, bit 4 = bit `i` of `qh`; `(q - 16) * d` |
| 7 | Q5_1 | 32 | 24 / 24 | `d` @0, `m` @2, `qh` u32 @4, `qs[16]` @8 | as Q5_0; `q * d + m` |
| 8 | Q8_0 | 32 | 34 / 36 | `d` @0, `qs[32]` i8 @2 | `d * qs[i]` (the 8 bytes of a group straddle three words) |
| 20 | IQ4_NL | 32 | 18 / 20 | `d` @0, `qs[16]` @2 | nibble as Q4_0; `d * IQ4NL_VALUES[q]` |
| 12 | Q4_K | 256 | 144 / 144 | `d` @0, `dmin` @2, `scales[12]` @4, `qs[128]` @16 | sub-block `s = i / 32` has 6-bit scale `sc` and min `mn` unpacked from `scales` (ggml's `get_scale_min_k4`); `qs` byte `32 (s / 2) + i % 32`, low nibble for even `s`, high for odd; `d * sc * q - dmin * mn` |
| 13 | Q5_K | 256 | 176 / 176 | `d` @0, `dmin` @2, `scales[12]` @4, `qh[32]` @16, `qs[128]` @48 | as Q4_K, bit 4 = bit `s` of `qh[i % 32]` |
| 14 | Q6_K | 256 | 210 / 212 | `ql[128]` @0, `qh[64]` @128, `scales[16]` i8 @192, `d` @208 | half `h = i / 128`, quarter `t = (i % 128) / 32`, `l = i % 32`: low 4 bits from `ql[64h + l + 32 (t & 1)]` (high nibble when `t >= 2`), 2 high bits `(qh[32h + l] >> 2t) & 3`; scale `scales[8h + l / 16 + 2t]`; `d * scale * (q - 32)` |
| 23 | IQ4_XS | 256 | 136 / 136 | `d` @0, `scales_h` u16 @2, `scales_l[4]` @4, `qs[128]` @8 | sub-block `s = i / 32`: 6-bit `ls` = nibble `s % 2` of `scales_l[s / 2]` plus bits `2s .. 2s + 1` of `scales_h` as bits 4-5; `d * (ls - 32) * IQ4NL_VALUES[q]`, `q` = nibble of `qs[16 s + (i % 16)]` (low for `i % 32 < 16`) |
| 18 | IQ3_XXS | 256 | 98 / 100 | `d` @0, grid indices `qs[64]` @2, per sub-block a u32 of scale and signs @66 + 4s | sub-block `s`, group `l = (i % 32) / 8`: `aux` = u32 @66 + 4s; `db = d * (0.5 + (aux >> 28)) * 0.5`; two `IQ3XXS_GRID` entries from bytes @2 + 8s + 2l and +1 give 4 magnitudes each; signs `ksign(aux >> 7l)`; weight `db * magnitude * sign` |
| 16 | IQ2_XXS | 256 | 66 / 68 | `d` @0, per sub-block 8 bytes @2 + 8s: `a0` u32 (4 grid indices), `a1` u32 (4 x 7 sign bits, 4-bit scale) | `db = d * (0.5 + (a1 >> 28)) * 0.25`; one `IQ2XXS_GRID` entry (8 magnitudes) from byte `l` of `a0`; signs `ksign(a1 >> 7l)`; weight `db * magnitude * sign` |

`ksign(i)` reproduces ggml's `ksigns_iq2xs` table: the 7 sign bits `i & 127` plus an eighth bit making the count of minus signs even (`bit 7 = popcount(i) & 1`).

The mapping matches ggml; `bellows-model`'s test `gpu_kernels_decode_every_type` compares the GPU result against its CPU dequantiser (itself checked against gguf-py output) for the types in its fixture file.

### The i-quant tables buffer

`prepare_gguf` uploads one buffer of 784 u32 words (3136 bytes), bound at binding 3 ("scales") of every GGUF pipeline:

| Words | Content | Read by |
|---|---|---|
| 0 .. 511 | `IQ2XXS_GRID`, each u64 entry as two words (low, high) | `iq2xxs_grid(i)` = `uvec2(gtab[2i], gtab[2i + 1])` |
| 512 .. 767 | `IQ3XXS_GRID` | `iq3xxs_grid(i)` = `gtab[512 + i]` |
| 768 .. 783 | `IQ4NL_VALUES` as f32 bit patterns | `iq4nl_value(i)` = `uintBitsToFloat(gtab[768 + i])` |

The source explains why a buffer rather than GLSL `const` arrays: dynamically indexed const arrays end up in scratch memory. Non-i-quant types bind the buffer too and ignore it.

## KV cache words (`KvFormat`)

| Format | Word | Write | Read |
|---|---|---|---|
| `F16` | two f16, element `2i` in the low half (`packHalf2x16`) | `kv_store`, `qkv_rope_store` | `unpackHalf2x16` |
| `Fp8` | four e4m3 bytes, element `4i + b` in byte `b` (`pack_fp8x4`) | `qkv_rope_store_fp8` | `fp8x4` (or `fp8x4_raw` with the 256 folded into the query scale) |

A pool is u32 `[slots, hkv, dim / KV_N]`: slot-major, then KV head, then the head's words. `fp8_byte` clamps to +-448, divides by 256, converts to f16 and rounds the f16 mantissa to 3 bits (nearest, ties to even), capping the magnitude at `0x7e` (448).
